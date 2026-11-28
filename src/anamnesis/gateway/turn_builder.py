"""Streaming speaker-turn builder, reconnect word deduplicator, and clinician role guesser.

Implements LLD v2.0 Section 3 ("Turning Deepgram results into segments" & "Speaker roles"):
  - Interim results (`is_final=False`) bypass storage and emit directly to the UI.
  - Final results (`is_final=True`) shift timestamps by `connection_offset_ms`, drop any
    replayed word with `end_ms <= last_committed_word_end_ms`, smooth 1-2 word low-confidence
    diarization flickers, and buffer into the active speaker's open turn.
  - Turns close on: speaker change, `speech_final=True`, `UtteranceEnd`, or `flush()`.
  - `ClinicianRoleGuesser` scores clinical phrasing & questions to guess who is the
    clinician immediately and emits a one-time `SpeakerRolePrompt` once two voices appear.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from anamnesis.domain.enums import SpeakerRole
from anamnesis.gateway.bilingual_guard import GuardedWord, guard_bilingual_turn

_SHORT_FLICKER_MAX_WORDS = 2
_LOW_DIARIZATION_CONF = 0.65

_CLINICIAN_PHRASES: tuple[str, ...] = (
    "let's move on",
    "let us move on",
    "hold that for",
    "range of motion",
    "any numbness",
    "any tingling",
    "pain scale",
    "zero to ten",
    "0 to 10",
    "straight leg",
    "therapeutic exercise",
    "manual therapy",
    "gait training",
    "deep breath",
    "push against my hand",
    "relax your",
    "how has your",
    "does it hurt when",
    "kab se",
)

_PATIENT_PHRASES: tuple[str, ...] = (
    "my knee",
    "my back",
    "my shoulder",
    "my neck",
    "hurts when i",
    "aches going",
    "mujhe",
    "mera",
    "meri",
    "dard hai",
)


@dataclass(frozen=True, slots=True)
class AsrWord:
    """Single diarized word parsed from Deepgram with session-monotonic millisecond bounds."""

    word: str
    punctuated_word: str
    start_ms: int
    end_ms: int
    confidence: float
    speaker: int
    speaker_confidence: float


@dataclass(frozen=True, slots=True)
class InterimTranscript:
    """Ephemeral greyed live caption forwarded straight to the browser UI."""

    speaker: int
    role: SpeakerRole
    text: str
    start_ms: int
    end_ms: int


@dataclass(frozen=True, slots=True)
class CompletedTurn:
    """Finalized, deduplicated speaker turn ready for encryption, DB storage, and Redis Stream."""

    seq: int
    speaker: int
    role: SpeakerRole
    start_ms: int
    end_ms: int
    text: str
    asr_conf: float
    urdu_cues: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SpeakerRolePrompt:
    """One-time prompt emitted once two voices appear so clinician can confirm role with 1 tap."""

    guessed_clinician_speaker: int
    speaker_roles: dict[int, SpeakerRole]
    sample_utterances: dict[int, str]


class ClinicianRoleGuesser:
    """Heuristic speaker-role classifier with explicit clinician override support."""

    def __init__(self, initial_mapping: dict[str, str] | None = None) -> None:
        self._explicit_roles: dict[int, SpeakerRole] = {}
        if initial_mapping:
            for k, v in initial_mapping.items():
                if k.isdigit():
                    self._explicit_roles[int(k)] = SpeakerRole(v)
        self._scores: dict[int, float] = {}
        self._samples: dict[int, str] = {}
        self._prompt_emitted = bool(self._explicit_roles)

    def role_for(self, speaker: int) -> SpeakerRole:
        if speaker in self._explicit_roles:
            return self._explicit_roles[speaker]
        if not self._scores:
            return SpeakerRole.UNKNOWN
        best_speaker, best_score = max(
            self._scores.items(),
            key=lambda kv: (kv[1], -kv[0]),
        )
        if len(self._scores) == 1:
            return SpeakerRole.CLINICIAN if best_score >= 1.0 else SpeakerRole.UNKNOWN
        return SpeakerRole.CLINICIAN if speaker == best_speaker else SpeakerRole.PATIENT

    def speaker_roles_json(self) -> dict[str, str]:
        speakers = set(self._scores) | set(self._explicit_roles)
        return {str(sp): self.role_for(sp).value for sp in sorted(speakers)}

    def confirm_clinician_speaker(self, clinician_speaker: int) -> dict[str, str]:
        """Lock in clinician speaker after a 'This is me' tap in the UI."""
        all_speakers = set(self._scores) | set(self._explicit_roles) | {clinician_speaker}
        for sp in all_speakers:
            self._explicit_roles[sp] = (
                SpeakerRole.CLINICIAN if sp == clinician_speaker else SpeakerRole.PATIENT
            )
        self._prompt_emitted = True
        return self.speaker_roles_json()

    def observe_turn(self, speaker: int, text: str) -> SpeakerRolePrompt | None:
        """Score a finalized turn and return a one-time `SpeakerRolePrompt` once 2 voices appear."""
        lower = text.lower()
        delta = 0.0
        if "?" in text:
            delta += 1.5
        for phrase in _CLINICIAN_PHRASES:
            if phrase in lower:
                delta += 2.0
        for phrase in _PATIENT_PHRASES:
            if phrase in lower:
                delta -= 1.5

        self._scores[speaker] = self._scores.get(speaker, 0.0) + delta
        if speaker not in self._samples and len(text.strip()) >= 4:
            self._samples[speaker] = text.strip()[:120]

        if not self._prompt_emitted and len(self._samples) >= 2:
            self._prompt_emitted = True
            guessed = max(self._scores.items(), key=lambda kv: (kv[1], -kv[0]))[0]
            roles = {sp: self.role_for(sp) for sp in sorted(self._samples)}
            return SpeakerRolePrompt(
                guessed_clinician_speaker=guessed,
                speaker_roles=roles,
                sample_utterances=dict(self._samples),
            )
        return None


def _majority_speaker(words: list[AsrWord], previous_speaker: int | None) -> int:
    if not words:
        return previous_speaker if previous_speaker is not None else 0
    if len(words) <= _SHORT_FLICKER_MAX_WORDS and previous_speaker is not None:
        mean_sp_conf = sum(w.speaker_confidence for w in words) / len(words)
        if mean_sp_conf < _LOW_DIARIZATION_CONF:
            return previous_speaker
    counts = Counter(w.speaker for w in words)
    return counts.most_common(1)[0][0]


def _parse_words(raw_words: list[dict[str, Any]], offset_ms: int) -> list[AsrWord]:
    parsed: list[AsrWord] = []
    for item in raw_words:
        raw_word = str(item.get("word", "")).strip()
        if not raw_word:
            continue
        start_ms = offset_ms + round(float(item.get("start", 0.0)) * 1_000)
        end_ms = offset_ms + round(float(item.get("end", 0.0)) * 1_000)
        if end_ms <= start_ms:
            end_ms = start_ms + 20
        parsed.append(
            AsrWord(
                word=raw_word,
                punctuated_word=str(item.get("punctuated_word") or raw_word).strip(),
                start_ms=start_ms,
                end_ms=end_ms,
                confidence=float(item.get("confidence", 1.0)),
                speaker=int(item.get("speaker", 0)),
                speaker_confidence=float(item.get("speaker_confidence", 1.0)),
            )
        )
    return parsed


class TurnBuilder:
    """Stateful streaming turn assembler with reconnect offset-stitching and deduplication."""

    def __init__(
        self,
        *,
        role_guesser: ClinicianRoleGuesser | None = None,
        initial_seq: int = 0,
    ) -> None:
        self._guesser = role_guesser if role_guesser is not None else ClinicianRoleGuesser()
        self._seq = initial_seq
        self._open_words: list[AsrWord] = []
        self._open_speaker: int | None = None
        self._last_speaker: int | None = None
        self._last_committed_word_end_ms: int = 0

    @property
    def role_guesser(self) -> ClinicianRoleGuesser:
        return self._guesser

    @property
    def last_committed_word_end_ms(self) -> int:
        """Exact session-clock watermark up to which final words have been accepted."""
        return self._last_committed_word_end_ms

    def handle_deepgram_message(
        self,
        message: dict[str, Any],
        *,
        connection_offset_ms: int = 0,
    ) -> tuple[
        InterimTranscript | None,
        list[CompletedTurn],
        SpeakerRolePrompt | None,
    ]:
        """Ingest one JSON message from Deepgram (`Results` or `UtteranceEnd`)."""
        msg_type = str(message.get("type", ""))
        if msg_type == "UtteranceEnd":
            turns, prompt = self._close_open_turn()
            return None, turns, prompt

        if msg_type != "Results":
            return None, [], None

        channel = message.get("channel") or {}
        alternatives = channel.get("alternatives") or []
        if not alternatives:
            return None, [], None
        alt = alternatives[0]
        raw_words = alt.get("words") or []
        transcript_str = str(alt.get("transcript", "")).strip()
        is_final = bool(message.get("is_final", False))
        speech_final = bool(message.get("speech_final", False))

        words = _parse_words(raw_words, connection_offset_ms)

        if not is_final:
            if not transcript_str and not words:
                return None, [], None
            sp = _majority_speaker(words, self._open_speaker or self._last_speaker)
            start_ms = (
                self._open_words[0].start_ms
                if self._open_words
                else (words[0].start_ms if words else self._last_committed_word_end_ms)
            )
            end_ms = words[-1].end_ms if words else start_ms + 100
            chunk_text = (
                transcript_str
                if transcript_str
                else " ".join(w.punctuated_word for w in words).strip()
            )
            prefix = (
                " ".join(w.punctuated_word for w in self._open_words).strip()
                if self._open_words and (self._open_speaker is None or self._open_speaker == sp)
                else ""
            )
            text = f"{prefix} {chunk_text}".strip() if prefix else chunk_text
            return (
                InterimTranscript(
                    speaker=sp,
                    role=self._guesser.role_for(sp),
                    text=text,
                    start_ms=start_ms,
                    end_ms=end_ms,
                ),
                [],
                None,
            )

        # Final result: drop words already committed prior to a Deepgram socket reconnect
        fresh_words = [w for w in words if w.end_ms > self._last_committed_word_end_ms]
        if not fresh_words:
            if speech_final and self._open_words:
                turns, prompt = self._close_open_turn()
                return None, turns, prompt
            return None, [], None

        self._last_committed_word_end_ms = max(
            self._last_committed_word_end_ms,
            fresh_words[-1].end_ms,
        )

        chunk_speaker = _majority_speaker(
            fresh_words,
            self._open_speaker if self._open_speaker is not None else self._last_speaker,
        )

        emitted_turns: list[CompletedTurn] = []
        prompt = None

        # If speaker changed mid-stream, close the previous speaker's open turn first
        if (
            self._open_words
            and self._open_speaker is not None
            and chunk_speaker != self._open_speaker
        ):
            closed, maybe_prompt = self._close_open_turn()
            emitted_turns.extend(closed)
            if maybe_prompt is not None:
                prompt = maybe_prompt

        if self._open_speaker is None:
            self._open_speaker = chunk_speaker
        self._open_words.extend(fresh_words)

        if speech_final:
            closed, maybe_prompt = self._close_open_turn()
            emitted_turns.extend(closed)
            if maybe_prompt is not None and prompt is None:
                prompt = maybe_prompt
            return None, emitted_turns, prompt

        # Still accumulating mid-sentence words; emit a live interim update so the UI stays live
        live_interim = InterimTranscript(
            speaker=self._open_speaker,
            role=self._guesser.role_for(self._open_speaker),
            text=" ".join(w.punctuated_word for w in self._open_words).strip(),
            start_ms=self._open_words[0].start_ms,
            end_ms=self._open_words[-1].end_ms,
        )
        return live_interim, emitted_turns, prompt

    def flush(self) -> tuple[list[CompletedTurn], SpeakerRolePrompt | None]:
        """Force-close any remaining open turn at session end."""
        return self._close_open_turn()

    def _close_open_turn(self) -> tuple[list[CompletedTurn], SpeakerRolePrompt | None]:
        if not self._open_words:
            self._open_speaker = None
            return [], None

        words = self._open_words
        speaker = (
            self._open_speaker
            if self._open_speaker is not None
            else _majority_speaker(words, self._last_speaker)
        )
        self._open_words = []
        self._open_speaker = None
        self._last_speaker = speaker

        guarded = guard_bilingual_turn(
            [
                GuardedWord(
                    word=w.word,
                    punctuated_word=w.punctuated_word,
                    confidence=w.confidence,
                )
                for w in words
            ]
        )
        if not guarded.text:
            return [], None

        self._seq += 1
        mean_conf = sum(w.confidence for w in words) / len(words)
        prompt = self._guesser.observe_turn(speaker, guarded.text)
        role = self._guesser.role_for(speaker)

        turn = CompletedTurn(
            seq=self._seq,
            speaker=speaker,
            role=role,
            start_ms=words[0].start_ms,
            end_ms=words[-1].end_ms,
            text=guarded.text,
            asr_conf=round(mean_conf, 4),
            urdu_cues=guarded.urdu_cues,
        )
        return [turn], prompt
