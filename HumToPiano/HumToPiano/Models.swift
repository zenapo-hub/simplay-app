import Foundation

/// Note names in semitone order starting from C.
enum NoteNames {
    static let english = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"]

    /// Display name with octave, e.g. "C4".
    static func name(midi: Int) -> String {
        englishName(midi: midi)
    }

    static func englishName(midi: Int) -> String {
        let index = ((midi % 12) + 12) % 12
        let octave = midi / 12 - 1
        return "\(english[index])\(octave)"
    }

    static func isBlackKey(midi: Int) -> Bool {
        [1, 3, 6, 8, 10].contains(((midi % 12) + 12) % 12)
    }

    static func frequency(midi: Int) -> Double {
        440.0 * pow(2.0, Double(midi - 69) / 12.0)
    }

    /// Converts a frequency to a fractional MIDI number (69 = A4, 440 Hz).
    static func midiFloat(frequency: Double) -> Double {
        69.0 + 12.0 * log2(frequency / 440.0)
    }
}

/// One note in a melody. Duration is measured in beats so the
/// tempo can change without changing the melody itself.
struct MelodyNote: Identifiable, Codable, Equatable, Sendable {
    var id: UUID
    var midi: Int
    var durationBeats: Double
    /// Pitch deviation measured while recording, in cents from the
    /// note (-50 to +50). nil for notes that were not recorded
    /// (keyboard, demo, older saved melodies). Used by the off-key
    /// correction layer to know what was actually sung.
    var centsDeviation: Double?
    /// Average detection confidence for the note, 0 to 1. nil if unknown.
    var confidence: Double?
    /// Silence after this note, in beats, before the next note starts
    /// (v4.9.5). Recorded hums keep the rests and breaths between
    /// phrases as real silence in playback instead of stretching the
    /// note to fill them. nil for keyboard/demo notes and for melodies
    /// saved by older versions, which play exactly as before.
    var restBeatsAfter: Double?
    /// Exact sung duration in seconds (v4.9.6). Recorded hums play
    /// back at the exact sung rhythm — no beat quantization, which
    /// drifted onsets by up to 0.3 s. Tempo scales these seconds
    /// (100 = as sung). nil for keyboard/demo/older saves, which
    /// play from beats exactly as before.
    var durationSeconds: Double?
    /// Exact rest after this note in seconds (v4.9.6), capped at
    /// 0.75 s so long pauses stay musical.
    var restSecondsAfter: Double?
    /// Playback velocity from the sung level (v4.9.6). nil = default.
    /// v5.0.0 removed the extra re-attack accent on repeated notes:
    /// repeats separate by a short gap, not by playing louder.
    var velocity: Double?
    /// True when this note came from a stepwise split or a
    /// phrase-gap ascent (v5.0.0). Its cents deviation is a plateau
    /// center offset, not a sung deviation, so the sharp-diatonic
    /// key correction must not snap it. nil for older saves and
    /// for notes from every other source.
    var fromStepwiseOrGap: Bool?
    /// Robust plateau center in fractional MIDI (v5.1.0); the
    /// joint key+label relabel measures from this. nil for
    /// keyboard/demo/older saves, which keep the old correction.
    var plateauCenter: Double?
    /// Low scoop note (v5.1.0); center undershoots the intent.
    var isScoop: Bool?
    /// Split/rescue-boundary note (v5.1.0); label moves +-1 only.
    var isSplitNote: Bool?
    /// Sub-threshold re-attack candidate inside this note
    /// (v5.2.0, final note only), seconds from its onset.
    /// Evidence for the marked final-repeat pattern completion
    /// in MelodyCorrection; nil otherwise and for older saves.
    var finalRepeatCandidateOffset: Double?

    init(id: UUID = UUID(), midi: Int, durationBeats: Double,
         centsDeviation: Double? = nil, confidence: Double? = nil,
         restBeatsAfter: Double? = nil,
         durationSeconds: Double? = nil, restSecondsAfter: Double? = nil,
         velocity: Double? = nil, fromStepwiseOrGap: Bool? = nil,
         plateauCenter: Double? = nil, isScoop: Bool? = nil,
         isSplitNote: Bool? = nil,
         finalRepeatCandidateOffset: Double? = nil) {
        self.id = id
        self.midi = midi
        self.durationBeats = durationBeats
        self.centsDeviation = centsDeviation
        self.confidence = confidence
        self.restBeatsAfter = restBeatsAfter
        self.durationSeconds = durationSeconds
        self.restSecondsAfter = restSecondsAfter
        self.velocity = velocity
        self.fromStepwiseOrGap = fromStepwiseOrGap
        self.plateauCenter = plateauCenter
        self.isScoop = isScoop
        self.isSplitNote = isSplitNote
        self.finalRepeatCandidateOffset = finalRepeatCandidateOffset
    }

    /// Rest after the note in beats; 0 when none was recorded.
    var restBeats: Double { max(0, restBeatsAfter ?? 0) }

    /// Sounding length plus the following rest: the time from this
    /// note's start to the next note's start, in beats.
    var spanBeats: Double { durationBeats + restBeats }

    private enum CodingKeys: String, CodingKey {
        case id, midi, durationBeats, centsDeviation, confidence, restBeatsAfter
        case durationSeconds, restSecondsAfter, velocity, fromStepwiseOrGap
        case plateauCenter, isScoop, isSplitNote
        case finalRepeatCandidateOffset
    }

    /// Backward-compatible decoding: melodies saved by versions 1-2
    /// have no deviation/confidence, and pre-4.9.5 saves have no rest;
    /// both load with nil in the new fields.
    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        id = try container.decode(UUID.self, forKey: .id)
        midi = try container.decode(Int.self, forKey: .midi)
        durationBeats = try container.decode(Double.self, forKey: .durationBeats)
        centsDeviation = try container.decodeIfPresent(Double.self, forKey: .centsDeviation)
        confidence = try container.decodeIfPresent(Double.self, forKey: .confidence)
        restBeatsAfter = try container.decodeIfPresent(Double.self, forKey: .restBeatsAfter)
        durationSeconds = try container.decodeIfPresent(Double.self, forKey: .durationSeconds)
        restSecondsAfter = try container.decodeIfPresent(Double.self, forKey: .restSecondsAfter)
        velocity = try container.decodeIfPresent(Double.self, forKey: .velocity)
        fromStepwiseOrGap = try container.decodeIfPresent(Bool.self, forKey: .fromStepwiseOrGap)
        plateauCenter = try container.decodeIfPresent(Double.self, forKey: .plateauCenter)
        isScoop = try container.decodeIfPresent(Bool.self, forKey: .isScoop)
        isSplitNote = try container.decodeIfPresent(Bool.self, forKey: .isSplitNote)
        finalRepeatCandidateOffset = try container.decodeIfPresent(Double.self, forKey: .finalRepeatCandidateOffset)
    }

    /// Sounding length and onset-to-onset span in seconds at a tempo.
    /// Exact-seconds notes (v4.9.6) scale from the sung rhythm
    /// (tempo 100 = as sung) and carve the articulation gap inside
    /// the note span without shifting any onset. v5.0.0 softens
    /// the articulation: 35 ms before a repeated note (was 120 ms,
    /// which chopped the line) and only 12 ms before a different
    /// legato note (was 40 ms), so the melody flows like the
    /// singing while repeats still re-attack. Beat notes play as
    /// before.
    func playbackTiming(tempo: Double, nextMidi: Int?)
        -> (sounding: Double, span: Double) {
        guard let durationSeconds else {
            let secondsPerBeat = 60.0 / max(tempo, 1)
            return (durationBeats * secondsPerBeat,
                    (durationBeats + restBeats) * secondsPerBeat)
        }
        let scale = 100.0 / max(tempo, 1)
        let duration = durationSeconds * scale
        let rest = max(0, restSecondsAfter ?? 0) * scale
        let span = duration + rest
        let isRepeat = nextMidi == midi
        var sounding: Double
        if rest <= 0.05 * scale {
            sounding = span - (isRepeat ? 0.035 : 0.012) * scale
        } else {
            sounding = duration
            if isRepeat {
                sounding = min(sounding, span - 0.035 * scale)
            }
        }
        return (max(0.07, sounding), span)
    }

    var name: String { NoteNames.name(midi: midi) }
    var frequency: Double { NoteNames.frequency(midi: midi) }

    /// Short duration label, e.g. "⅜", "1", "1½". v5.1.0:
    /// recorded notes carry continuous durations (seconds / 0.6),
    /// so round to the nearest eighth beat for display only —
    /// exact-equality matching showed "length 0" for almost
    /// every recorded note. The stored value is unchanged.
    var durationLabel: String {
        let eighths = max(1, Int((durationBeats * 8).rounded()))
        let whole = eighths / 8
        let fractionText: String
        switch eighths % 8 {
        case 1: fractionText = "⅛"
        case 2: fractionText = "¼"
        case 3: fractionText = "⅜"
        case 4: fractionText = "½"
        case 5: fractionText = "⅝"
        case 6: fractionText = "¾"
        case 7: fractionText = "⅞"
        default: fractionText = ""
        }
        if whole == 0 { return fractionText }
        return "\(whole)\(fractionText)"
    }
}

/// A melody saved on the device.
struct SavedMelody: Identifiable, Codable, Equatable {
    var id: UUID
    var name: String
    var notes: [MelodyNote]
    var tempo: Double
    var createdAt: Date

    init(id: UUID = UUID(), name: String, notes: [MelodyNote], tempo: Double, createdAt: Date = Date()) {
        self.id = id
        self.name = name
        self.notes = notes
        self.tempo = tempo
        self.createdAt = createdAt
    }
}
