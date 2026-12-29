import AVFoundation
import SwiftUI
import UIKit

/// State for the Guitar Chords world — completely self-contained.
/// The imported chord progression, the key chosen for it, and
/// strumming live here only.
@MainActor
final class ChordsViewModel: ObservableObject {
    /// Chord progression detected from the most recently imported song, in its original key.
    @Published private(set) var chords: [DetectedChordSegment] = []
    @Published private(set) var title: String = ""
    @Published private(set) var statusMessage: String?
    /// Target key the user chose for easier playing. nil = the original.
    @Published var targetKey: MusicalKey?

    private let synth = PianoSynth()

    /// Key estimated from the chord progression.
    var sourceKey: MusicalKey {
        ChordProgression.estimatedKey(chords)
    }

    /// Shift applied to the chords to reach the target key, by the smallest interval.
    var shift: Int {
        guard let targetKey, !chords.isEmpty else { return 0 }
        let raw = ((targetKey.tonic - sourceKey.tonic) % 12 + 12) % 12
        return raw <= 6 ? raw : raw - 12
    }

    /// The chords as currently displayed and played.
    var effectiveChords: [DetectedChordSegment] {
        chords.map { $0.transposed(by: shift) }
    }

    /// The easiest key to play this progression in, if it differs
    /// from the current key — for example, moving from a key with
    /// lots of barre chords to one with open chords like G, C, D, Am.
    var easyKeySuggestion: (key: MusicalKey, openCount: Int, uniqueCount: Int)? {
        guard let suggestion = ChordProgression.easiestKeySuggestion(
            segments: chords, sourceKey: sourceKey) else { return nil }
        let currentKey = targetKey ?? sourceKey
        guard suggestion.key != currentKey else { return nil }
        return (suggestion.key, suggestion.openCount, suggestion.uniqueCount)
    }

    var shareText: String {
        ChordProgression.shareText(
            title: title,
            segments: effectiveChords,
            keyName: (targetKey ?? sourceKey).englishName)
    }

    /// Receives a song-import result into the chords world only.
    func loadImported(_ outcome: ImportOutcome, title: String) {
        chords = outcome.chords
        self.title = title
        targetKey = nil
        var message = "Found guitar chords in \"\(title)\": \(ChordProgression.summary(outcome.chords)). Tap a chord to hear it and see its fingering."
        if outcome.truncatedAudio {
            message += " Only the first minute of the track was analyzed."
        }
        message += " Note: chord detection from a full song is an estimate — it is more accurate when the harmony is clear, and it is worth checking by ear."
        statusMessage = message
    }

    func resetToOriginalKey() {
        targetKey = nil
    }

    func applyEasyKey() {
        guard let suggestion = easyKeySuggestion else { return }
        targetKey = suggestion.key
    }

    /// Strums a guitar chord: the fingering's notes one after another, slightly apart.
    func playGuitarChord(_ chord: GuitarChord) {
        let session = AVAudioSession.sharedInstance()
        try? session.setCategory(.playAndRecord, mode: .default,
                                 options: [.defaultToSpeaker, .allowBluetoothA2DP])
        try? session.setActive(true)
        let midiNotes = chord.fingering.midiNotes
        Task { [weak self] in
            for midi in midiNotes {
                guard let self, !Task.isCancelled else { return }
                self.synth.play(midi: midi, duration: 1.6, velocity: 0.8)
                try? await Task.sleep(nanoseconds: 45_000_000)
            }
        }
    }
}

/// The Guitar Chords world: import a song, a timed chord
/// progression, strumming, fingering diagrams, sharing, and
/// changing key to play more easily.
struct ChordsView: View {
    @ObservedObject var viewModel: ChordsViewModel
    @State private var showImport = false
    @State private var selectedChordIndex: Int? = nil
    @State private var copiedChords = false

    var body: some View {
        ScrollView {
            VStack(spacing: 18) {
                chordsBanner
                header
                importButton
                if let status = viewModel.statusMessage {
                    banner(text: status)
                }
                if viewModel.chords.isEmpty {
                    emptyState
                } else {
                    chordsSection
                    keySection
                }
                licensesSection
            }
            .padding()
        }
        .background(Brand.cream.opacity(0.55).ignoresSafeArea())
        .navigationTitle("🎸 Guitar Chords")
        .navigationBarTitleDisplayMode(.inline)
        .sheet(isPresented: $showImport) {
            SongImportView { outcome, title in
                viewModel.loadImported(outcome, title: title)
            }
        }
        .onChange(of: viewModel.chords) { _, _ in
            selectedChordIndex = nil
            copiedChords = false
        }
        .onChange(of: viewModel.targetKey) { _, _ in
            copiedChords = false
        }
    }

    /// Chords-world banner: a guitar and fingering diagrams, in
    /// the same style as the home-screen artwork.
    private var chordsBanner: some View {
        Image("SimplayChordsBanner")
            .resizable()
            .scaledToFill()
            .frame(maxWidth: .infinity)
            .frame(height: 160)
            .clipShape(RoundedRectangle(cornerRadius: 20))
            .shadow(color: Brand.ink.opacity(0.15), radius: 8, y: 3)
            .accessibilityLabel("Simplay — guitar with fingering diagrams and a sleeping dog")
    }

    private var header: some View {
        VStack(spacing: 4) {
            Text("🎸 Guitar Chords")
                .font(.title2.bold())
            Text("Import a song from the internet or your device and get its chord progression — including add2, 6, maj7, and m6 chords — with a fingering for every chord. Then change key to play it more easily.")
                .font(.subheadline)
                .foregroundColor(.secondary)
                .multilineTextAlignment(.center)
        }
    }

    private var importButton: some View {
        Button {
            showImport = true
        } label: {
            HStack(spacing: 10) {
                Image(systemName: "music.note.list")
                    .font(.title3)
                Text(viewModel.chords.isEmpty ? "Import a Song" : "Import Another Song")
                    .font(.headline)
            }
            .foregroundColor(.white)
            .frame(maxWidth: .infinity)
            .padding(.vertical, 14)
            .background(Brand.ink)
            .clipShape(RoundedRectangle(cornerRadius: 16))
        }
        .buttonStyle(.plain)
    }

    private var emptyState: some View {
        VStack(spacing: 8) {
            Text("No song imported yet")
                .font(.headline)
            Text("Search for a song by name, paste a direct link to an audio file, or pick a file from your device — the chords will appear here with timings and fingerings.")
                .font(.subheadline)
                .foregroundColor(.secondary)
                .multilineTextAlignment(.center)
        }
        .frame(maxWidth: .infinity)
        .padding(16)
        .background(Color.white.opacity(0.65))
        .clipShape(RoundedRectangle(cornerRadius: 16))
    }

    private func banner(text: String) -> some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: "info.circle.fill")
                .foregroundColor(.blue)
            Text(text)
                .font(.subheadline)
            Spacer()
        }
        .padding(12)
        .background(Color.blue.opacity(0.10))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    // MARK: Chord progression

    private var chordsSection: some View {
        let segments = viewModel.effectiveChords
        return VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                Text("Chord Progression")
                    .font(.headline)
                Spacer()
                Text(viewModel.title)
                    .font(.subheadline)
                    .foregroundColor(.secondary)
                    .lineLimit(1)
            }

            Text(ChordProgression.summary(segments))
                .font(.title3.bold())
                .foregroundColor(Brand.orange)
                .frame(maxWidth: .infinity, alignment: .leading)
                .environment(\.layoutDirection, .leftToRight)

            LazyVGrid(columns: [GridItem(.adaptive(minimum: 76), spacing: 8)], spacing: 8) {
                ForEach(Array(segments.enumerated()), id: \.element.id) { index, segment in
                    Button {
                        selectedChordIndex = index
                        viewModel.playGuitarChord(segment.chord)
                    } label: {
                        VStack(spacing: 2) {
                            Text(segment.chord.name)
                                .font(.headline)
                            Text(segment.startLabel)
                                .font(.caption)
                                .foregroundColor(.secondary)
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 10)
                        .background(selectedChordIndex == index
                                    ? Brand.orange.opacity(0.25)
                                    : Color.secondary.opacity(0.10))
                        .overlay(
                            RoundedRectangle(cornerRadius: 12)
                                .stroke(selectedChordIndex == index
                                        ? Brand.orange : Color.clear, lineWidth: 1.5)
                        )
                        .clipShape(RoundedRectangle(cornerRadius: 12))
                    }
                    .buttonStyle(.plain)
                }
            }
            .environment(\.layoutDirection, .leftToRight)

            if let index = selectedChordIndex, segments.indices.contains(index) {
                chordDetail(segment: segments[index])
            } else {
                Text("Tap a chord to hear it strummed and see its guitar fingering.")
                    .font(.caption)
                    .foregroundColor(.secondary)
            }

            HStack(spacing: 10) {
                ShareLink(item: viewModel.shareText) {
                    Label("Share Chords", systemImage: "square.and.arrow.up")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)

                Button {
                    UIPasteboard.general.string = viewModel.shareText
                    copiedChords = true
                } label: {
                    Label(copiedChords ? "Copied ✓" : "Copy Text",
                          systemImage: "doc.on.doc")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
            }
            .font(.subheadline)

            Text("Chord detection is an estimate from the full audio — it is more accurate when the harmony is clear.")
                .font(.caption)
                .foregroundColor(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(14)
        .background(Brand.orange.opacity(0.08))
        .clipShape(RoundedRectangle(cornerRadius: 16))
    }

    private func chordDetail(segment: DetectedChordSegment) -> some View {
        HStack(alignment: .center, spacing: 16) {
            ChordDiagramView(chord: segment.chord, width: 130)
            VStack(alignment: .leading, spacing: 8) {
                Text(segment.chord.name)
                    .font(.title.bold())
                Text(segment.chord.displayName)
                    .font(.subheadline)
                    .foregroundColor(.secondary)
                Text("Starts at \(segment.startLabel), lasts about \(Int(segment.durationSeconds.rounded())) seconds")
                    .font(.caption)
                    .foregroundColor(.secondary)
                Button {
                    viewModel.playGuitarChord(segment.chord)
                } label: {
                    Label("Strum Again", systemImage: "music.note")
                }
                .buttonStyle(.borderedProminent)
                .font(.subheadline)
            }
            Spacer()
        }
        .padding(12)
        .background(Color.white.opacity(0.65))
        .clipShape(RoundedRectangle(cornerRadius: 14))
    }

    // MARK: Changing key for easier playing

    private var keySection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Change Key to Play More Easily")
                .font(.headline)
            Text(keyCaption)
                .font(.caption)
                .foregroundColor(.secondary)

            if let suggestion = viewModel.easyKeySuggestion {
                Button {
                    viewModel.applyEasyKey()
                } label: {
                    Label("Move to the easiest key: \(suggestion.key.displayName) (\(suggestion.openCount) of \(suggestion.uniqueCount) open chords)",
                          systemImage: "wand.and.stars")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .font(.subheadline)
            }

            HStack(spacing: 10) {
                Picker("Target key", selection: $viewModel.targetKey) {
                    Text("Original key (\(viewModel.sourceKey.displayName))")
                        .tag(MusicalKey?.none)
                    ForEach(MusicalKey.all) { key in
                        Text("\(key.displayName)")
                            .tag(MusicalKey?.some(key))
                    }
                }
                .pickerStyle(.menu)
                .frame(maxWidth: .infinity, alignment: .leading)

                if viewModel.targetKey != nil {
                    Button("Back to Original Key") {
                        viewModel.resetToOriginalKey()
                    }
                    .buttonStyle(.bordered)
                    .font(.subheadline)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(14)
        .background(Color.white.opacity(0.65))
        .clipShape(RoundedRectangle(cornerRadius: 16))
    }

    private var keyCaption: String {
        guard let target = viewModel.targetKey else {
            return "Key estimated from the song: \(viewModel.sourceKey.displayName). If the chords are hard to finger, move the whole progression to a more comfortable key — the chords, diagrams, and strumming update together, and the original is kept."
        }
        let shift = viewModel.shift
        let direction: String
        if shift > 0 {
            direction = "raised by \(shift) semitones"
        } else if shift < 0 {
            direction = "lowered by \(-shift) semitones"
        } else {
            direction = "at the same pitch as the original"
        }
        var caption = "Now in \(target.displayName) — \(direction) (original: \(viewModel.sourceKey.displayName)). You can go back to the original key at any time."
        if target.isMinor != viewModel.sourceKey.isMinor {
            caption += " Note: you switched to \(target.isMinor ? "minor" : "major"), so the shift is based on the tonic interval only."
        }
        return caption
    }

    private var licensesSection: some View {
        DisclosureGroup("Licenses & Credits") {
            VStack(alignment: .leading, spacing: 6) {
                Text("Song import: search and previews come from Apple's official service (iTunes Search). Downloaded audio is analyzed on this device only and deleted after analysis.")
                Text("Chord detection and fingerings are computed inside the app, with no external libraries.")
            }
            .font(.caption)
            .foregroundColor(.secondary)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.top, 6)
        }
        .font(.subheadline)
    }
}
