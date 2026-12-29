import Foundation

/// Export to a standard MIDI file (Standard MIDI File) that can be opened
/// in GarageBand, Logic, MuseScore and the like: melody only (format 0)
/// or the whole pop band arrangement, one channel per instrument (format 1).
enum MIDIExporter {
    static let ticksPerBeat = 480

    static func makeMIDIFile(notes: [MelodyNote], tempo: Double, name: String) throws -> URL {
        let data = midiData(notes: notes, tempo: tempo)

        let safeName = name
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: "/", with: "-")
            .replacingOccurrences(of: ":", with: "-")
        let fileName = (safeName.isEmpty ? "Melody" : safeName) + ".mid"
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(fileName)
        try data.write(to: url, options: .atomic)
        return url
    }

    static func midiData(notes: [MelodyNote], tempo: Double) -> Data {
        var track = Data()

        // Meta event: tempo (microseconds per beat).
        let microsecondsPerBeat = Int(60_000_000.0 / max(tempo, 1))
        track.append(variableLengthQuantity(0))
        track.append(contentsOf: [0xFF, 0x51, 0x03])
        track.append(UInt8((microsecondsPerBeat >> 16) & 0xFF))
        track.append(UInt8((microsecondsPerBeat >> 8) & 0xFF))
        track.append(UInt8(microsecondsPerBeat & 0xFF))

        // Instrument selection: grand piano (General MIDI program 0), channel 0.
        track.append(variableLengthQuantity(0))
        track.append(contentsOf: [0xC0, 0x00])

        // v4.9.5: rests after notes become silence in the MIDI file.
        var pendingRestTicks = 0
        for note in notes {
            let midi = UInt8(max(0, min(127, note.midi)))
            let ticks = max(1, Int((note.durationBeats * Double(ticksPerBeat)).rounded()))

            // Note On, after any rest that followed the previous note
            track.append(variableLengthQuantity(pendingRestTicks))
            track.append(contentsOf: [0x90, midi, 92])
            // Note Off after the note's length
            track.append(variableLengthQuantity(ticks))
            track.append(contentsOf: [0x80, midi, 0])
            pendingRestTicks = max(0, Int((note.restBeats * Double(ticksPerBeat)).rounded()))
        }

        // End of track
        track.append(variableLengthQuantity(0))
        track.append(contentsOf: [0xFF, 0x2F, 0x00])

        var data = Data()
        // MThd header: format 0, one track, 480 ticks per beat.
        data.append(contentsOf: Array("MThd".utf8))
        data.append(bigEndian32(6))
        data.append(bigEndian16(0))
        data.append(bigEndian16(1))
        data.append(bigEndian16(UInt16(ticksPerBeat)))
        // MTrk track
        data.append(contentsOf: Array("MTrk".utf8))
        data.append(bigEndian32(UInt32(track.count)))
        data.append(track)
        return data
    }

    // MARK: - Pop band arrangement export (multi-channel)

    /// A format 1 MIDI file with a separate channel for each instrument: melody (piano),
    /// guitar, bass, and drums on channel 10 with standard General MIDI sounds.
    static func makeArrangementMIDIFile(arrangement: Arrangement,
                                        tempo: Double,
                                        name: String,
                                        includeMelody: Bool,
                                        includeGuitar: Bool,
                                        includeBass: Bool,
                                        includeDrums: Bool) throws -> URL {
        let data = arrangementMIDIData(arrangement: arrangement, tempo: tempo,
                                       includeMelody: includeMelody,
                                       includeGuitar: includeGuitar,
                                       includeBass: includeBass,
                                       includeDrums: includeDrums)
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let base = trimmed.isEmpty ? "Melody" : trimmed
        let safeName = (base + " - Pop Band Arrangement")
            .replacingOccurrences(of: "/", with: "-")
            .replacingOccurrences(of: ":", with: "-")
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(safeName + ".mid")
        try data.write(to: url, options: .atomic)
        return url
    }

    static func arrangementMIDIData(arrangement: Arrangement,
                                    tempo: Double,
                                    includeMelody: Bool,
                                    includeGuitar: Bool,
                                    includeBass: Bool,
                                    includeDrums: Bool) -> Data {
        var tracks: [Data] = [conductorTrack(arrangement: arrangement, tempo: tempo)]

        if includeMelody {
            tracks.append(instrumentTrack(name: "Melody (Piano)", channel: 0,
                                          program: 0, events: arrangement.melodyEvents))
        }
        if includeGuitar {
            tracks.append(instrumentTrack(name: "Guitar", channel: 1,
                                          program: 25, events: arrangement.guitarEvents))
        }
        if includeBass {
            tracks.append(instrumentTrack(name: "Bass", channel: 2,
                                          program: 33, events: arrangement.bassEvents))
        }
        if includeDrums {
            tracks.append(instrumentTrack(name: "Drums", channel: 9,
                                          program: nil, events: arrangement.drumEvents))
        }

        var data = Data()
        data.append(contentsOf: Array("MThd".utf8))
        data.append(bigEndian32(6))
        data.append(bigEndian16(1)) // format 1: several tracks in parallel
        data.append(bigEndian16(UInt16(tracks.count)))
        data.append(bigEndian16(UInt16(ticksPerBeat)))
        for track in tracks {
            data.append(contentsOf: Array("MTrk".utf8))
            data.append(bigEndian32(UInt32(track.count)))
            data.append(track)
        }
        return data
    }

    private static func conductorTrack(arrangement: Arrangement, tempo: Double) -> Data {
        var track = Data()
        // Track name
        track.append(metaEvent(type: 0x03, payload: Array("Conductor".utf8)))
        // Tempo
        let microsecondsPerBeat = Int(60_000_000.0 / max(tempo, 1))
        track.append(variableLengthQuantity(0))
        track.append(contentsOf: [0xFF, 0x51, 0x03])
        track.append(UInt8((microsecondsPerBeat >> 16) & 0xFF))
        track.append(UInt8((microsecondsPerBeat >> 8) & 0xFF))
        track.append(UInt8(microsecondsPerBeat & 0xFF))
        // 4/4 time signature
        track.append(metaEvent(type: 0x58, payload: [4, 2, 24, 8]))
        // Key signature
        let sharpsFlats = keySignatureSharpsFlats(tonic: arrangement.tonicPitchClass,
                                                  isMinor: arrangement.isMinor)
        track.append(metaEvent(type: 0x59,
                               payload: [UInt8(bitPattern: Int8(sharpsFlats)),
                                         arrangement.isMinor ? 1 : 0]))
        track.append(variableLengthQuantity(0))
        track.append(contentsOf: [0xFF, 0x2F, 0x00])
        return track
    }

    private static func keySignatureSharpsFlats(tonic: Int, isMinor: Bool) -> Int {
        // In minor, the accidentals are those of the relative major.
        let majorTonic = isMinor ? (tonic + 3) % 12 : tonic
        let map = [0: 0, 7: 1, 2: 2, 9: 3, 4: 4, 11: 5, 6: 6,
                   5: -1, 10: -2, 3: -3, 8: -4, 1: -5]
        return map[majorTonic] ?? 0
    }

    private struct TimedBytes {
        var tick: Int
        var order: Int // note off before note on at the same tick
        var bytes: [UInt8]
    }

    private static func instrumentTrack(name: String, channel: UInt8,
                                        program: UInt8?,
                                        events: [TrackEvent]) -> Data {
        var track = Data()
        track.append(metaEvent(type: 0x03, payload: Array(name.utf8)))
        if let program {
            track.append(variableLengthQuantity(0))
            track.append(contentsOf: [0xC0 | channel, program])
        }

        var timed: [TimedBytes] = []
        for event in events {
            let startTick = max(0, Int((event.startBeat * Double(ticksPerBeat)).rounded()))
            let lengthTicks = max(30, Int((event.durationBeats * Double(ticksPerBeat)).rounded()))
            let midi = UInt8(max(0, min(127, event.midi)))
            let velocity = UInt8(max(1, min(127, Int((event.velocity * 110).rounded()))))
            timed.append(TimedBytes(tick: startTick, order: 1,
                                    bytes: [0x90 | channel, midi, velocity]))
            timed.append(TimedBytes(tick: startTick + lengthTicks, order: 0,
                                    bytes: [0x80 | channel, midi, 0]))
        }
        timed.sort { lhs, rhs in
            if lhs.tick != rhs.tick { return lhs.tick < rhs.tick }
            return lhs.order < rhs.order
        }

        var lastTick = 0
        for item in timed {
            track.append(variableLengthQuantity(item.tick - lastTick))
            track.append(contentsOf: item.bytes)
            lastTick = item.tick
        }
        track.append(variableLengthQuantity(0))
        track.append(contentsOf: [0xFF, 0x2F, 0x00])
        return track
    }

    private static func metaEvent(type: UInt8, payload: [UInt8]) -> Data {
        var data = Data()
        data.append(variableLengthQuantity(0))
        data.append(contentsOf: [0xFF, type])
        data.append(variableLengthQuantity(payload.count))
        data.append(contentsOf: payload)
        return data
    }

    /// Variable-length number encoding, as MIDI requires for delta times.
    private static func variableLengthQuantity(_ value: Int) -> Data {
        var value = max(0, value)
        var bytes: [UInt8] = [UInt8(value & 0x7F)]
        value >>= 7
        while value > 0 {
            bytes.insert(UInt8((value & 0x7F) | 0x80), at: 0)
            value >>= 7
        }
        return Data(bytes)
    }

    private static func bigEndian16(_ value: UInt16) -> Data {
        Data([UInt8(value >> 8), UInt8(value & 0xFF)])
    }

    private static func bigEndian32(_ value: UInt32) -> Data {
        Data([
            UInt8((value >> 24) & 0xFF),
            UInt8((value >> 16) & 0xFF),
            UInt8((value >> 8) & 0xFF),
            UInt8(value & 0xFF)
        ])
    }
}
