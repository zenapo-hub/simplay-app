import AVFoundation
import Foundation

/// A simple piano synthesizer: the sound is built from harmonics with a decay envelope,
/// with no sample files. Several audio players in parallel let the tail of one note
/// keep sounding while the next note starts, like on a real piano.
final class PianoSynth {
    private let engine = AVAudioEngine()
    private var players: [AVAudioPlayerNode] = []
    private var nextPlayerIndex = 0
    private var bufferCache: [String: AVAudioPCMBuffer] = [:]
    private let sampleRate = 44_100.0
    private var format: AVAudioFormat?

    init() {
        format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1)
        guard let format else { return }
        for _ in 0..<10 {
            let player = AVAudioPlayerNode()
            engine.attach(player)
            engine.connect(player, to: engine.mainMixerNode, format: format)
            players.append(player)
        }
        engine.mainMixerNode.outputVolume = 0.9
    }

    /// Release time constant for an articulation gap (v5.0.0, soft
    /// articulation). One definition used by both the playback loop
    /// and `prepare`, so the cached buffer always matches what
    /// plays. A real rest still damps fast enough to be heard as
    /// silence (35 ms, was a hard 20 ms), a repeated note releases
    /// gently (50 ms), and a legato step barely releases at all
    /// (100 ms, was 70 ms) so the line stays connected.
    static func releaseTau(gap: Double) -> Double {
        if gap >= 0.10 { return 0.035 }
        if gap >= 0.03 { return 0.05 }
        return 0.10
    }

    /// Plays one note. `duration` is the sounding length of the note;
    /// a short tail keeps decaying a little after it. When a real rest
    /// follows the note, pass a smaller `releaseTau` so the sound is
    /// damped quickly and the rest is heard as silence (v4.9.5).
    func play(midi: Int, duration: Double, velocity: Double = 0.9,
              releaseTau: Double = 0.14) {
        guard let buffer = buffer(midi: midi, duration: duration, velocity: velocity,
                                  releaseTau: releaseTau) else { return }
        startEngineIfNeeded()
        guard engine.isRunning, !players.isEmpty else { return }

        let player = players[nextPlayerIndex % players.count]
        nextPlayerIndex += 1
        player.stop()
        player.scheduleBuffer(buffer, at: nil, options: [], completionHandler: nil)
        player.play()
    }

    func stopAll() {
        for player in players {
            player.stop()
        }
    }

    /// Prepares the notes of a whole melody in advance, so playback does not stall
    /// midway while a note is being built.
    func prepare(notes: [MelodyNote], tempo: Double) {
        for (index, note) in notes.enumerated() {
            let nextMidi = index + 1 < notes.count ? notes[index + 1].midi : nil
            let timing = note.playbackTiming(tempo: tempo, nextMidi: nextMidi)
            let gap = timing.span - timing.sounding
            _ = buffer(midi: note.midi, duration: timing.sounding,
                       velocity: note.velocity ?? 0.9,
                       releaseTau: Self.releaseTau(gap: gap))
        }
    }

    private func startEngineIfNeeded() {
        guard !engine.isRunning else { return }
        engine.prepare()
        do {
            try engine.start()
        } catch {
            // If the audio engine didn't start, there is simply no sound — no crash.
        }
    }

    private func buffer(midi: Int, duration: Double, velocity: Double,
                        releaseTau: Double = 0.14) -> AVAudioPCMBuffer? {
        let clampedDuration = min(max(duration, 0.08), 8.0)
        let key = "\(midi)-\(Int((clampedDuration * 20).rounded()))-\(Int(velocity * 10))-\(Int((releaseTau * 100).rounded()))"
        if let cached = bufferCache[key] { return cached }
        guard let format else { return nil }

        // v4.9.5: shorter tail (was 1.2s). A long reverberant tail
        // smeared phrases into each other and filled the rests, so the
        // playback did not resemble the singing.
        let tail = 0.55
        let totalSeconds = clampedDuration + tail
        let frameCount = AVAudioFrameCount(totalSeconds * sampleRate)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount),
              let channel = buffer.floatChannelData?[0] else {
            return nil
        }
        buffer.frameLength = frameCount

        let fundamental = NoteNames.frequency(midi: midi)
        // Low notes decay more slowly, like long strings on a piano.
        let baseTau = min(2.4, max(0.65, 190.0 / fundamental))
        let harmonicCount = 8

        for frame in 0..<Int(frameCount) {
            let time = Double(frame) / sampleRate

            // Fast attack of about 5 milliseconds, like a hammer striking a string.
            let attack = min(1.0, time / 0.005)

            // After the note ends, an additional, faster decay (key release).
            var release = 1.0
            if time > clampedDuration {
                release = exp(-(time - clampedDuration) / max(releaseTau, 0.02))
            }

            var value = 0.0
            for harmonic in 1...harmonicCount {
                let harmonicNumber = Double(harmonic)
                // Slight inharmonicity of real piano strings.
                let frequency = fundamental * harmonicNumber
                    * (1.0 + 0.00018 * harmonicNumber * harmonicNumber).squareRoot()
                if frequency > sampleRate / 2 - 100 { break }
                let amplitude = pow(0.58, harmonicNumber - 1) / harmonicNumber.squareRoot()
                let tau = baseTau / (1.0 + 0.55 * (harmonicNumber - 1))
                value += amplitude * sin(2.0 * Double.pi * frequency * time) * exp(-time / tau)
            }

            let sample = value * attack * release * velocity * 0.42
            channel[frame] = Float(max(-1.0, min(1.0, sample)))
        }

        // Don't let the cache grow without bound.
        if bufferCache.count > 120 { bufferCache.removeAll() }
        bufferCache[key] = buffer
        return buffer
    }
}
