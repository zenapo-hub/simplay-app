import SwiftUI

@main
struct HumToPianoApp: App {
    var body: some Scene {
        WindowGroup {
            HomeView()
                .environment(\.layoutDirection, .leftToRight)
        }
    }
}
