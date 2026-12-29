import SwiftUI

/// The Simplay hum world: manual recording, pitch detection, a note
/// editor, piano, pop band, off-key correction, key, demo,
/// saved melodies, and MIDI. There is no song import and no guitar
/// chords here — those live in a completely separate world (ChordsView).
/// The home screen owns the viewModel and passes it in here.
struct ContentView: View {
    @ObservedObject var viewModel: AppViewModel
    var initialAction: EditorAction? = nil
    @State private var showClearConfirmation = false
    @State private var didRunInitialAction = false

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(spacing: 18) {
                    humBanner
                    header
                    liveNoteCard
                    recordButton
                        .id("recordSection")
                    if viewModel.isRecording {
                        levelMeter
                    }
                    mlSection
                    if let error = viewModel.errorMessage {
                        banner(text: error, color: .red, icon: "exclamationmark.triangle.fill")
                    }
                    if let status = viewModel.statusMessage {
                        banner(text: status, color: .blue, icon: "info.circle.fill")
                    }
                    PianoKeyboardView(
                        liveMidi: viewModel.liveMidi,
                        playingMidi: playingMidi,
                        onTapKey: { viewModel.tapKey(midi: $0) }
                    )
                    Toggle("Tapping a key adds it to the melody", isOn: $viewModel.addKeyboardNotes)
                        .font(.subheadline)
                    melodySection
                    controlsSection
                    keySection
                    correctionSection
                    bandSection
                    saveSection
                    savedSection
                        .id("savedSection")
                    licensesSection
                }
                .padding()
            }
            .background(Brand.cream.opacity(0.55).ignoresSafeArea())
            .navigationTitle("🎤 Hum a Melody")
            .navigationBarTitleDisplayMode(.inline)
            .sheet(item: $viewModel.exportFile) { file in
                ShareSheet(items: file.urls)
            }
            .confirmationDialog("Delete the entire current melody?",
                                isPresented: $showClearConfirmation,
                                titleVisibility: .visible) {
                Button("Delete All", role: .destructive) { viewModel.clearAll() }
                Button("Cancel", role: .cancel) {}
            }
            .onAppear { runInitialAction(proxy: proxy) }
        }
    }

    /// The entry action from the home screen, run once per entry into the editor.
    private func runInitialAction(proxy: ScrollViewProxy) {
        guard !didRunInitialAction, let action = initialAction else { return }
        didRunInitialAction = true
        switch action {
        case .record:
            // Never start recording automatically: scroll to the record
            // button and wait for the user to tap when ready.
            viewModel.prepareForRecording()
            Task { @MainActor in
                try? await Task.sleep(nanoseconds: 400_000_000)
                withAnimation {
                    proxy.scrollTo("recordSection", anchor: .center)
                }
            }
        case .demo:
            viewModel.loadDemoMelody()
        case .saved:
            Task { @MainActor in
                try? await Task.sleep(nanoseconds: 400_000_000)
                withAnimation {
                    proxy.scrollTo("savedSection", anchor: .top)
                }
            }
        }
    }

    private var playingMidi: Int? {
        guard let index = viewModel.playingIndex,
              viewModel.correction.notes.indices.contains(index) else { return nil }
        return viewModel.correction.notes[index].midi
    }

    // MARK: Smart detection (ML)

    private var mlSection: some View {
        VStack(alignment: .leading, spacing: 4) {
            Toggle("Smart detection (ML)", isOn: $viewModel.useMLDetection)
                .font(.subheadline.bold())
                .disabled(viewModel.isRecording)
            Text(mlCaption)
                .font(.caption)
                .foregroundColor(.secondary)
            if let diagnostics = viewModel.diagnosticsLine {
                Text(diagnostics)
                    .font(.caption2.monospaced())
                    .foregroundColor(.secondary)
            }
            if viewModel.hasDebugRecording {
                Button {
                    viewModel.shareDebugRecording()
                } label: {
                    Label("Share Debug Recording", systemImage: "square.and.arrow.up")
                }
                .buttonStyle(.bordered)
                .font(.subheadline)
                Text("Shares exactly what the app heard (WAV) plus diagnostics, only when you tap. The recording is kept in memory only and replaced by the next recording.")
                    .font(.caption)
                    .foregroundColor(.secondary)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var mlCaption: String {
        if viewModel.isRecording, let engine = viewModel.activeEngine {
            return "Active engine: \(engine.displayName). The model runs only on the iPhone, with no internet."
        }
        return viewModel.useMLDetection
            ? "On-device SwiftF0 model: more resilient to noise and quiet humming. Very high whistling switches to the automatic fallback."
            : "The regular detection from version 2, without ML."
    }

    // MARK: Key and transposition

    private var keySection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Key")
                .font(.headline)
            if viewModel.notes.isEmpty {
                Text("Once there is a melody, its key will appear here and you will be able to move it to any other key — for example, to fit your voice.")
                    .font(.caption)
                    .foregroundColor(.secondary)
            } else {
                HStack(spacing: 10) {
                    Picker("Target key", selection: $viewModel.targetKey) {
                        Text("Original key (\(viewModel.detectedKey.displayName))")
                            .tag(MusicalKey?.none)
                        ForEach(MusicalKey.all) { key in
                            Text(key.displayName)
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
                Text(keyCaption)
                    .font(.caption)
                    .foregroundColor(.secondary)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var keyCaption: String {
        guard let target = viewModel.targetKey else {
            return "Detected key: \(viewModel.detectedKey.displayName). Choose another key to get the same notes in the new key — the notes, piano, band, and MIDI will all move together."
        }
        let shift = viewModel.keyShift
        let direction: String
        if shift > 0 {
            direction = "the melody was raised by \(shift) semitones"
        } else if shift < 0 {
            direction = "the melody was lowered by \(-shift) semitones"
        } else {
            direction = "the melody stayed at the same pitch"
        }
        var caption = "Now in \(target.displayName) — \(direction) from the original (\(viewModel.detectedKey.displayName)). The original melody is preserved, and you can return to it at any time."
        if target.isMinor != viewModel.detectedKey.isMinor {
            caption += " Note: you switched to \(target.isMinor ? "minor" : "major"), so the shift is based only on the interval between the tonics — the character of the melody itself has not changed."
        }
        return caption
    }

    // MARK: Off-key correction

    private var correctionSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Off-Key Correction")
                .font(.headline)
            Picker("Off-Key Correction", selection: $viewModel.correctionStrength) {
                ForEach(CorrectionStrength.allCases) { strength in
                    Text(strength.displayName).tag(strength)
                }
            }
            .pickerStyle(.segmented)
            Text(correctionCaption)
                .font(.caption)
                .foregroundColor(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var correctionCaption: String {
        switch viewModel.correctionStrength {
        case .off:
            return "The melody plays exactly as recorded, including off-key notes."
        case .gentle, .strong:
            let count = viewModel.correction.correctedCount
            if count > 0 {
                return "The app works out from the key and the melody which note you meant — \(count) notes were corrected (marked in orange). Long-press a note to undo its correction. The original melody does not change."
            }
            return "The app will correct off-key notes based on the key and the whole melody, and mark what was corrected. The original melody does not change."
        }
    }

    // MARK: Licenses

    private var licensesSection: some View {
        DisclosureGroup("Licenses and Credits") {
            VStack(alignment: .leading, spacing: 6) {
                Text("Smart detection: the SwiftF0 model by Lars Nieradzik, MIT license (code and weights). Note: according to its author, some of the model's training data is not permitted for commercial use — check this before any commercial publication.")
                Text("Running the model: a pure-Swift implementation inside the app, with no external libraries.")
                Text("Microphone audio is processed only on the device and is never sent to the internet.")
            }
            .font(.caption)
            .foregroundColor(.secondary)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.top, 6)
        }
        .font(.subheadline)
    }

    // MARK: Screen sections

    /// Hum-world banner: piano, microphone, and floating notes,
    /// in the same style as the home-screen artwork.
    private var humBanner: some View {
        Image("SimplayHumBanner")
            .resizable()
            .scaledToFill()
            .frame(maxWidth: .infinity)
            .frame(height: 160)
            .clipShape(RoundedRectangle(cornerRadius: 20))
            .shadow(color: Brand.ink.opacity(0.15), radius: 8, y: 3)
            .accessibilityLabel("Simplay — piano and microphone with floating notes and a sleeping dog")
    }

    private var header: some View {
        VStack(spacing: 4) {
            Text("🎹 Simplay")
                .font(.title2.bold())
            Text("Hum, whistle, or sing \"la la la\" — and the app will turn it into notes, a piano melody, and a tune with a pop band, in any key you choose.")
                .font(.subheadline)
                .foregroundColor(.secondary)
                .multilineTextAlignment(.center)
        }
    }

    private var liveNoteCard: some View {
        VStack(spacing: 8) {
            if let midi = viewModel.liveMidi {
                Text(NoteNames.name(midi: midi))
                    .font(.system(size: 44, weight: .bold, design: .rounded))
                    .foregroundColor(.orange)
                Text("\(Int(viewModel.liveFrequency.rounded())) Hz")
                    .font(.subheadline)
                    .foregroundColor(.secondary)
                tuningMeter
            } else {
                Text(viewModel.isRecording ? "Listening…" : "—")
                    .font(.system(size: 36, weight: .bold, design: .rounded))
                    .foregroundColor(.secondary)
                Text(viewModel.isRecording
                     ? "Hum one clear note and hold it for a moment"
                     : "Tap the record button and start humming")
                    .font(.subheadline)
                    .foregroundColor(.secondary)
            }
        }
        .frame(maxWidth: .infinity)
        .padding()
        .background(Color.secondary.opacity(0.08))
        .clipShape(RoundedRectangle(cornerRadius: 16))
    }

    /// Tuning meter: the needle is centered when the pitch is exactly on the note.
    private var tuningMeter: some View {
        VStack(spacing: 2) {
            GeometryReader { geometry in
                let width = geometry.size.width
                let position = width * CGFloat(viewModel.liveCents + 50) / 100
                ZStack(alignment: .leading) {
                    Capsule()
                        .fill(Color.secondary.opacity(0.25))
                        .frame(height: 6)
                    Rectangle()
                        .fill(Color.secondary)
                        .frame(width: 2, height: 14)
                        .offset(x: width / 2 - 1)
                    Circle()
                        .fill(abs(viewModel.liveCents) <= 12 ? Color.green : Color.orange)
                        .frame(width: 16, height: 16)
                        .offset(x: max(0, min(width - 16, position - 8)))
                }
            }
            .frame(height: 16)
            .environment(\.layoutDirection, .leftToRight)
            Text(viewModel.liveCents == 0
                 ? "Exactly on pitch"
                 : (viewModel.liveCents > 0
                    ? "\(viewModel.liveCents) cents above the note"
                    : "\(-viewModel.liveCents) cents below the note"))
                .font(.caption)
                .foregroundColor(.secondary)
        }
    }

    private var recordButton: some View {
        Button {
            viewModel.toggleRecording()
        } label: {
            HStack(spacing: 10) {
                Image(systemName: viewModel.isRecording ? "stop.circle.fill" : "mic.circle.fill")
                    .font(.title)
                Text(viewModel.isRecording ? "Stop Recording" : "Start Recording")
                    .font(.headline)
            }
            .foregroundColor(.white)
            .frame(maxWidth: .infinity)
            .padding(.vertical, 14)
            .background(viewModel.isRecording ? Color.red : Color.accentColor)
            .clipShape(RoundedRectangle(cornerRadius: 16))
        }
        .buttonStyle(.plain)
    }

    /// Live input level meter (v5.0.0): raw microphone level
    /// while recording, with a marker at the ~0.08 RMS level
    /// below which recognition gets unreliable, and a plain
    /// warning when the take is too quiet (or the model is not
    /// confident despite audible input).
    private var levelMeter: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "waveform")
                    .foregroundColor(.secondary)
                Text("Input level")
                    .font(.subheadline.bold())
                Spacer()
                Text(viewModel.inputPeakRMS >= 0.08
                     ? "Good level" : "Quiet")
                    .font(.caption)
                    .foregroundColor(viewModel.inputPeakRMS >= 0.08
                                     ? .green : .orange)
            }
            GeometryReader { geometry in
                let width = geometry.size.width
                // Square-root scale: quiet singing still moves
                // the bar; the marker sits at 0.08 RMS.
                let fraction = min(1.0, (viewModel.liveInputLevel / 0.16)
                    .squareRoot())
                let marker = (0.08 / 0.16).squareRoot()
                ZStack(alignment: .leading) {
                    Capsule()
                        .fill(Color.secondary.opacity(0.20))
                        .frame(height: 10)
                    Capsule()
                        .fill(viewModel.tooQuietWarning
                              ? Color.orange : Color.green)
                        .frame(width: max(10, width * CGFloat(fraction)), height: 10)
                    Rectangle()
                        .fill(Color.secondary)
                        .frame(width: 2, height: 16)
                        .offset(x: width * CGFloat(marker) - 1)
                }
            }
            .frame(height: 16)
            .environment(\.layoutDirection, .leftToRight)
            if viewModel.tooQuietWarning {
                Label("Too quiet — move phone closer",
                      systemImage: "exclamationmark.triangle.fill")
                    .font(.subheadline.bold())
                    .foregroundColor(.orange)
                Text("Hum a little louder, close to the iPhone, so the notes are recognized clearly.")
                    .font(.caption)
                    .foregroundColor(.secondary)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(Color.secondary.opacity(0.08))
        .clipShape(RoundedRectangle(cornerRadius: 12))
        .accessibilityLabel(viewModel.tooQuietWarning
                            ? "Input level: too quiet, move phone closer"
                            : "Input level")
    }

    private func banner(text: String, color: Color, icon: String) -> some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: icon)
                .foregroundColor(color)
            Text(text)
                .font(.subheadline)
            Spacer()
        }
        .padding(12)
        .background(color.opacity(0.10))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private var melodySection: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Melody")
                    .font(.headline)
                Spacer()
                Text("\(viewModel.notes.count) notes")
                    .font(.subheadline)
                    .foregroundColor(.secondary)
            }
            if let diagnostics = viewModel.diagnosticsLine {
                Text(diagnostics)
                    .font(.caption2.monospaced())
                    .foregroundColor(.secondary)
            }

            if viewModel.notes.isEmpty {
                Text("No notes yet. Record a hum, play the keyboard, or load the demo melody below.")
                    .font(.subheadline)
                    .foregroundColor(.secondary)
            } else {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 64), spacing: 8)], spacing: 8) {
                    ForEach(Array(viewModel.effectiveNotes.enumerated()), id: \.element.id) { index, note in
                        let correctedNote = viewModel.correction.notes[index]
                        let wasCorrected = correctedNote.midi != note.midi
                        let isExcluded = viewModel.excludedCorrectionIDs.contains(note.id)
                        Button {
                            viewModel.playSingleNote(correctedNote)
                        } label: {
                            VStack(spacing: 2) {
                                HStack(spacing: 3) {
                                    if wasCorrected {
                                        Image(systemName: "wand.and.stars")
                                            .font(.caption2)
                                            .foregroundColor(.orange)
                                    }
                                    Text(correctedNote.name)
                                        .font(.subheadline.bold())
                                }
                                if wasCorrected {
                                    Text("instead of \(note.name)")
                                        .font(.caption2)
                                        .foregroundColor(.orange)
                                }
                                Text("length \(note.durationLabel)")
                                    .font(.caption2)
                                    .foregroundColor(.secondary)
                            }
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 8)
                            .background(chipColor(index: index))
                            .overlay(
                                RoundedRectangle(cornerRadius: 10)
                                    .stroke(wasCorrected ? Color.orange.opacity(0.7)
                                            : Color.clear, lineWidth: 1)
                            )
                            .clipShape(RoundedRectangle(cornerRadius: 10))
                        }
                        .buttonStyle(.plain)
                        .contextMenu {
                            if wasCorrected {
                                Button {
                                    viewModel.toggleCorrectionExclusion(id: note.id)
                                } label: {
                                    Label("Undo correction for this note",
                                          systemImage: "arrow.uturn.backward")
                                }
                            } else if isExcluded {
                                Button {
                                    viewModel.toggleCorrectionExclusion(id: note.id)
                                } label: {
                                    Label("Allow correction for this note",
                                          systemImage: "wand.and.stars")
                                }
                            }
                            Button(role: .destructive) {
                                viewModel.deleteNote(id: note.id)
                            } label: {
                                Label("Delete this note", systemImage: "trash")
                            }
                        }
                    }
                }
                Text("Tap a note to play it. Long-press: undo its correction or delete it. Orange note = corrected from off-key.")
                    .font(.caption)
                    .foregroundColor(.secondary)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func chipColor(index: Int) -> Color {
        if viewModel.playingIndex == index {
            return Color.green.opacity(0.35)
        }
        if viewModel.correction.notes.indices.contains(index),
           viewModel.effectiveNotes.indices.contains(index),
           viewModel.correction.notes[index].midi != viewModel.effectiveNotes[index].midi {
            return Color.orange.opacity(0.18)
        }
        return Color.secondary.opacity(0.10)
    }

    private var controlsSection: some View {
        VStack(spacing: 14) {
            HStack(spacing: 10) {
                Button {
                    viewModel.togglePlayback()
                } label: {
                    Label(viewModel.isPlaying ? "Stop" : "Play on Piano",
                          systemImage: viewModel.isPlaying ? "stop.fill" : "play.fill")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .disabled(viewModel.notes.isEmpty && !viewModel.isPlaying)

                Button {
                    viewModel.loadDemoMelody()
                } label: {
                    Label("Demo Melody", systemImage: "music.note")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
            }

            HStack(spacing: 10) {
                Button {
                    viewModel.deleteLastNote()
                } label: {
                    Label("Delete Last", systemImage: "delete.left")
                }
                .buttonStyle(.bordered)
                .disabled(viewModel.notes.isEmpty)

                Button(role: .destructive) {
                    showClearConfirmation = true
                } label: {
                    Label("Clear All", systemImage: "trash")
                }
                .buttonStyle(.bordered)
                .disabled(viewModel.notes.isEmpty)

                Spacer()
            }
            .font(.subheadline)

            VStack(spacing: 4) {
                HStack {
                    Text("Tempo")
                        .font(.subheadline.bold())
                    Spacer()
                    Text("\(Int(viewModel.tempo)) beats per minute")
                        .font(.subheadline)
                        .foregroundColor(.secondary)
                }
                Slider(value: $viewModel.tempo, in: 50...180, step: 1)
                    .onChange(of: viewModel.tempo) { _, _ in
                        viewModel.stopArrangement()
                    }
            }
        }
    }

    // MARK: Pop band

    private var bandSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                Text("🎸 Pop Band")
                    .font(.headline)
                Spacer()
                Text("Drums • Bass • Guitar")
                    .font(.subheadline)
                    .foregroundColor(.secondary)
            }

            if viewModel.notes.isEmpty {
                Text("Once there is a melody, the band will join it here with chords, bass, and drums. You can also load the demo melody and hear it with the band right away.")
                    .font(.subheadline)
                    .foregroundColor(.secondary)
            } else if let arrangement = viewModel.arrangement {
                Text("Detected key: \(arrangement.keyDisplayName)")
                    .font(.subheadline.bold())

                chordChips(arrangement: arrangement)

                Button {
                    viewModel.toggleArrangementPlayback()
                } label: {
                    HStack(spacing: 10) {
                        if viewModel.isPreparingArrangement {
                            ProgressView()
                                .tint(.white)
                            Text("Preparing the arrangement…")
                                .font(.headline)
                        } else {
                            Image(systemName: viewModel.isPlayingArrangement
                                  ? "stop.fill" : "play.fill")
                            Text(viewModel.isPlayingArrangement
                                 ? "Stop the Band" : "Play with the Band")
                                .font(.headline)
                        }
                    }
                    .foregroundColor(.white)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 12)
                    .background(Color.purple)
                    .clipShape(RoundedRectangle(cornerRadius: 14))
                }
                .buttonStyle(.plain)

                VStack(alignment: .leading, spacing: 6) {
                    Text("Energy")
                        .font(.subheadline.bold())
                    Picker("Energy", selection: $viewModel.energy) {
                        ForEach(ArrangementEnergy.allCases) { energy in
                            Text(energy.displayName).tag(energy)
                        }
                    }
                    .pickerStyle(.segmented)
                }

                VStack(alignment: .leading, spacing: 6) {
                    Text("Mixer")
                        .font(.subheadline.bold())
                    LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())],
                              spacing: 8) {
                        Toggle("🥁 Drums", isOn: $viewModel.includeDrums)
                        Toggle("🎸 Guitar", isOn: $viewModel.includeGuitar)
                        Toggle("🎵 Bass", isOn: $viewModel.includeBass)
                        Toggle("🎹 Piano (melody)", isOn: $viewModel.includeMelodyPiano)
                    }
                    .font(.subheadline)
                }

                if arrangement.correctedCount > 0 {
                    Text("In this arrangement, \(arrangement.correctedCount) notes were corrected based on the key and the melody. You can change the correction strength in \"Off-Key Correction\" above.")
                        .font(.caption)
                        .foregroundColor(.secondary)
                }

                HStack(spacing: 10) {
                    Button {
                        viewModel.tryAnotherArrangement()
                    } label: {
                        Label("Try Another Arrangement", systemImage: "dice")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)

                    Button {
                        viewModel.exportArrangementMIDI()
                    } label: {
                        Label("Arrangement MIDI", systemImage: "square.and.arrow.up")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                }
                .font(.subheadline)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(14)
        .background(Color.purple.opacity(0.07))
        .clipShape(RoundedRectangle(cornerRadius: 16))
    }

    private func chordChips(arrangement: Arrangement) -> some View {
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 56), spacing: 8)], spacing: 8) {
            ForEach(Array(arrangement.chords.enumerated()), id: \.offset) { index, chord in
                VStack(spacing: 2) {
                    Text(chord.name)
                        .font(.subheadline.bold())
                    Text("Bar \(index + 1)")
                        .font(.caption2)
                        .foregroundColor(.secondary)
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 8)
                .background(viewModel.currentBar == index
                            ? Color.purple.opacity(0.35)
                            : Color.secondary.opacity(0.10))
                .clipShape(RoundedRectangle(cornerRadius: 10))
            }
        }
        // The chord progression reads left to right, like sheet music.
        .environment(\.layoutDirection, .leftToRight)
    }

    private var saveSection: some View {
        VStack(spacing: 10) {
            HStack(spacing: 10) {
                TextField("Melody name", text: $viewModel.melodyName)
                    .textFieldStyle(.roundedBorder)
                Button {
                    viewModel.saveCurrentMelody()
                } label: {
                    Label("Save", systemImage: "square.and.arrow.down")
                }
                .buttonStyle(.borderedProminent)
                .disabled(viewModel.notes.isEmpty)
            }

            Button {
                viewModel.exportMIDI()
            } label: {
                Label("Export Melody-Only MIDI", systemImage: "square.and.arrow.up")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.bordered)
            .disabled(viewModel.notes.isEmpty)
        }
    }

    private var savedSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Saved Melodies")
                .font(.headline)

            if viewModel.savedMelodies.isEmpty {
                Text("Melodies you save will appear here and stay on the device.")
                    .font(.subheadline)
                    .foregroundColor(.secondary)
            } else {
                ForEach(viewModel.savedMelodies) { melody in
                    HStack(spacing: 10) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(melody.name)
                                .font(.subheadline.bold())
                            Text("\(melody.notes.count) notes • \(melody.createdAt.formatted(date: .abbreviated, time: .shortened))")
                                .font(.caption)
                                .foregroundColor(.secondary)
                        }
                        Spacer()
                        Button("Load") {
                            viewModel.loadSavedMelody(melody)
                        }
                        .buttonStyle(.bordered)
                        Button(role: .destructive) {
                            viewModel.deleteSavedMelody(id: melody.id)
                        } label: {
                            Image(systemName: "trash")
                        }
                        .buttonStyle(.bordered)
                        .accessibilityLabel("Delete \(melody.name)")
                    }
                    .padding(10)
                    .background(Color.secondary.opacity(0.08))
                    .clipShape(RoundedRectangle(cornerRadius: 12))
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

#Preview {
    NavigationStack {
        ContentView(viewModel: AppViewModel())
    }
}
