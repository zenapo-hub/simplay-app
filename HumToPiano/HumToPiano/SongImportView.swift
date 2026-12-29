import SwiftUI
import UniformTypeIdentifiers

/// Song-import screen for the chords world: search by name
/// (Apple's official preview), a direct link to an audio file,
/// or a file from the device. The result — a guitar chord
/// progression — returns via callback to the chords world only.
struct SongImportView: View {
    @StateObject private var viewModel: ImportViewModel
    @State private var showFileImporter = false
    @Environment(\.dismiss) private var dismiss

    init(onImported: @escaping (ImportOutcome, String) -> Void) {
        _viewModel = StateObject(wrappedValue: ImportViewModel(onImported: onImported))
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    introText
                    if viewModel.isWorking {
                        workingSection
                    }
                    if let error = viewModel.errorMessage {
                        banner(text: error)
                    }
                    fileSection
                    Divider()
                    searchSection
                    Divider()
                    directURLSection
                }
                .padding()
            }
            .navigationTitle("Import a Song — Guitar Chords")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Close") { dismiss() }
                }
            }
            .fileImporter(isPresented: $showFileImporter,
                          allowedContentTypes: [.audio],
                          allowsMultipleSelection: false) { result in
                switch result {
                case .success(let urls):
                    if let url = urls.first {
                        viewModel.importFile(url: url)
                    }
                case .failure:
                    viewModel.errorMessage = "Choosing the file failed. Please try again."
                }
            }
            .onChange(of: viewModel.shouldDismiss) { _, shouldDismiss in
                if shouldDismiss { dismiss() }
            }
        }
    }

    private var introText: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("The app will listen to the song and return its guitar chords, with a fingering for every chord.")
                .font(.subheadline.bold())
            Text("Honestly: chord detection from a full song is an estimate — vocals, instruments, and drums are all mixed together. It works best when the harmony is clear, for example with prominent guitar or piano. Search analyzes Apple's official 30-second preview, and up to one minute of audio is analyzed. The analysis runs on the iPhone only.")
                .font(.caption)
                .foregroundColor(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var workingSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(viewModel.workingTitle)
                .font(.subheadline.bold())
            ProgressView(value: viewModel.progress)
            HStack {
                Text("\(Int(viewModel.progress * 100))% — downloading and detecting chords…")
                    .font(.caption)
                    .foregroundColor(.secondary)
                Spacer()
                Button("Cancel", role: .destructive) {
                    viewModel.cancelImport()
                }
                .font(.subheadline)
            }
        }
        .padding(12)
        .background(Color.accentColor.opacity(0.08))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    private func banner(text: String) -> some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundColor(.red)
            Text(text)
                .font(.subheadline)
            Spacer()
        }
        .padding(12)
        .background(Color.red.opacity(0.10))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }

    // MARK: Search by name

    private var searchSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("🔎 Search for a Song by Name")
                .font(.headline)
            Text("Searches Apple's catalog and analyzes the official 30-second preview.")
                .font(.caption)
                .foregroundColor(.secondary)
            HStack(spacing: 10) {
                TextField("Song or artist name", text: $viewModel.searchText)
                    .textFieldStyle(.roundedBorder)
                    .submitLabel(.search)
                    .onSubmit { viewModel.search() }
                Button {
                    viewModel.search()
                } label: {
                    if viewModel.isSearching {
                        ProgressView()
                    } else {
                        Label("Search", systemImage: "magnifyingglass")
                    }
                }
                .buttonStyle(.borderedProminent)
                .disabled(viewModel.isSearching || viewModel.isWorking
                          || viewModel.searchText.trimmingCharacters(
                                in: .whitespacesAndNewlines).isEmpty)
            }

            if viewModel.didSearch && viewModel.results.isEmpty && !viewModel.isSearching {
                Text("No songs with a preview were found for that name. Try another name, or add the artist's name.")
                    .font(.subheadline)
                    .foregroundColor(.secondary)
            }

            ForEach(viewModel.results) { song in
                Button {
                    viewModel.importSong(song)
                } label: {
                    HStack(spacing: 12) {
                        AsyncImage(url: song.artworkURL) { image in
                            image.resizable().scaledToFill()
                        } placeholder: {
                            Image(systemName: "music.note")
                                .foregroundColor(.secondary)
                        }
                        .frame(width: 44, height: 44)
                        .background(Color.secondary.opacity(0.12))
                        .clipShape(RoundedRectangle(cornerRadius: 8))

                        VStack(alignment: .leading, spacing: 2) {
                            Text(song.title)
                                .font(.subheadline.bold())
                                .foregroundColor(.primary)
                                .multilineTextAlignment(.leading)
                            Text(song.artist)
                                .font(.caption)
                                .foregroundColor(.secondary)
                                .multilineTextAlignment(.leading)
                        }
                        Spacer()
                        Image(systemName: "waveform")
                            .foregroundColor(.accentColor)
                    }
                    .padding(10)
                    .background(Color.secondary.opacity(0.08))
                    .clipShape(RoundedRectangle(cornerRadius: 12))
                }
                .buttonStyle(.plain)
                .disabled(viewModel.isWorking)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    // MARK: Direct link

    private var directURLSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("🔗 Direct Link to an Audio File")
                .font(.headline)
            Text("Paste a link that points directly to an MP3, M4A, or WAV file. Links to YouTube, Spotify, or web pages won't work — only the audio file itself.")
                .font(.caption)
                .foregroundColor(.secondary)
            TextField("https://…/song.mp3", text: $viewModel.directURLText)
                .textFieldStyle(.roundedBorder)
                .keyboardType(.URL)
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled()
                .environment(\.layoutDirection, .leftToRight)
            Button {
                viewModel.importDirectURL()
            } label: {
                Label("Download and Analyze the Link", systemImage: "arrow.down.circle")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.bordered)
            .disabled(viewModel.isWorking
                      || viewModel.directURLText.trimmingCharacters(
                            in: .whitespacesAndNewlines).isEmpty)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    // MARK: File from the device

    private var fileSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("📁 Import File")
                .font(.headline)
            Text("Choose an audio file from your iPhone — for example, a recording or a song you have saved. The original file stays untouched; only a temporary copy is analyzed.")
                .font(.caption)
                .foregroundColor(.secondary)
            Button {
                showFileImporter = true
            } label: {
                Label("Import File", systemImage: "folder.fill")
                    .font(.headline)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 6)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
            .disabled(viewModel.isWorking)
            .accessibilityLabel("Import File")
            .accessibilityHint("Choose an audio file from your iPhone to analyze its guitar chords")
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// State for the import screen: search, download, and background analysis with progress and cancellation.
@MainActor
final class ImportViewModel: ObservableObject {
    @Published var searchText = ""
    @Published var results: [SongSearchResult] = []
    @Published var isSearching = false
    @Published var didSearch = false
    @Published var directURLText = ""
    @Published var isWorking = false
    @Published var progress: Double = 0
    @Published var workingTitle = ""
    @Published var errorMessage: String?
    @Published var shouldDismiss = false

    private let onImported: (ImportOutcome, String) -> Void
    private var searchTask: Task<Void, Never>?
    private var workTask: Task<ImportOutcome, Error>?

    init(onImported: @escaping (ImportOutcome, String) -> Void) {
        self.onImported = onImported
    }

    func search() {
        let term = searchText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !term.isEmpty, !isSearching else { return }
        isSearching = true
        errorMessage = nil
        searchTask?.cancel()
        searchTask = Task { [weak self] in
            do {
                let found = try await ITunesSearch.search(term: term)
                guard let self, !Task.isCancelled else { return }
                self.results = found
                self.didSearch = true
            } catch is CancellationError {
                // A new search replaced the previous one.
            } catch let error as SongImportError {
                self?.errorMessage = error.message
            } catch {
                self?.errorMessage = SongImportError.searchFailed.message
            }
            self?.isSearching = false
        }
    }

    func importSong(_ song: SongSearchResult) {
        let title = song.artist.isEmpty ? song.title : "\(song.title) — \(song.artist)"
        runImport(title: title) { progress in
            try await SongImporter.analyzeDownload(
                url: song.previewURL, progress: progress)
        }
    }

    func importDirectURL() {
        let text = directURLText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let url = URL(string: text), url.host != nil else {
            errorMessage = SongImportError.invalidURL.message
            return
        }
        guard url.scheme?.lowercased() == "https" else {
            errorMessage = SongImportError.notHTTPS.message
            return
        }
        let fileName = url.deletingPathExtension().lastPathComponent
        let title = fileName.isEmpty ? "Song from link" : fileName
        runImport(title: title) { progress in
            try await SongImporter.analyzeDownload(
                url: url, progress: progress)
        }
    }

    func importFile(url: URL) {
        let title = url.deletingPathExtension().lastPathComponent
        runImport(title: title.isEmpty ? "Audio file" : title) { progress in
            // A file from the Files app needs security-scoped access;
            // copy it to our own temporary file and analyze it there.
            let accessing = url.startAccessingSecurityScopedResource()
            defer {
                if accessing { url.stopAccessingSecurityScopedResource() }
            }
            let ext = url.pathExtension.isEmpty ? "m4a" : url.pathExtension
            let copy = FileManager.default.temporaryDirectory
                .appendingPathComponent("import-file-\(UUID().uuidString).\(ext)")
            do {
                try FileManager.default.copyItem(at: url, to: copy)
            } catch {
                throw SongImportError.cannotDecode
            }
            defer { try? FileManager.default.removeItem(at: copy) }
            return try await SongImporter.analyzeFile(
                url: copy, progress: progress)
        }
    }

    func cancelImport() {
        workTask?.cancel()
    }

    /// Runs an import in the background: downloading and analysis
    /// don't block the screen, progress updates, and it can be
    /// cancelled midway.
    private func runImport(
        title: String,
        operation: @escaping @Sendable (@Sendable (Double) -> Void)
            async throws -> ImportOutcome
    ) {
        guard !isWorking else { return }
        isWorking = true
        progress = 0
        workingTitle = "Analyzing \"\(title)\""
        errorMessage = nil

        let progressHandler: @Sendable (Double) -> Void = { [weak self] fraction in
            // A fixed copy of the weak reference before the nested Task.
            let viewModel = self
            Task { @MainActor in
                viewModel?.progress = fraction
            }
        }
        let work = Task.detached(priority: .userInitiated) {
            try await operation(progressHandler)
        }
        workTask = work

        Task { [weak self] in
            do {
                let outcome = try await work.value
                guard let self else { return }
                self.onImported(outcome, title)
                self.shouldDismiss = true
            } catch is CancellationError {
                self?.errorMessage = nil
            } catch let error as SongImportError {
                self?.errorMessage = error.message
            } catch {
                self?.errorMessage = SongImportError.network.message
            }
            self?.isWorking = false
            self?.workTask = nil
        }
    }
}
