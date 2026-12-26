import AppKit
import Security

let bundleID = "com.anthropic.claudefordesktop"
let requirementText = "anchor apple generic and certificate leaf[subject.OU] = Q6L2SF6YDW and identifier \"com.anthropic.claudefordesktop\""
let workspace = NSWorkspace.shared

func verify(_ url: URL, _ requirement: SecRequirement) -> Bool {
    var code: SecStaticCode?
    let flags = SecCSFlags()
    guard SecStaticCodeCreateWithPath(url as CFURL, flags, &code) == errSecSuccess,
          let code else { return false }
    return SecStaticCodeCheckValidity(code, flags, requirement) == errSecSuccess
}

func draftURL(from data: Data) -> URL? {
    guard data.count <= 120_000, let text = String(data: data, encoding: .ascii),
          let parts = URLComponents(string: text), parts.scheme == "claude",
          ["claude.ai", "code", "cowork"].contains(parts.host), parts.path == "/new",
          parts.user == nil, parts.password == nil, parts.port == nil, parts.fragment == nil,
          let items = parts.queryItems, items.count == 1, items[0].name == "q",
          let prompt = items[0].value, !prompt.isEmpty, prompt.utf16.count <= 12_000
    else { return nil }
    return parts.url
}

let flags = Array(CommandLine.arguments.dropFirst())
guard flags.isEmpty || flags == ["--check"] else { exit(2) }
let candidates = workspace.urlsForApplications(withBundleIdentifier: bundleID)
guard !candidates.isEmpty else { exit(3) }
var requirement: SecRequirement?
guard SecRequirementCreateWithString(requirementText as CFString, [], &requirement) == errSecSuccess,
      let requirement, let app = candidates.first(where: { verify($0, requirement) }) else { exit(4) }
if flags == ["--check"] { exit(0) }
guard let url = draftURL(from: FileHandle.standardInput.readDataToEndOfFile()) else { exit(2) }
let configuration = NSWorkspace.OpenConfiguration()
configuration.activates = true
configuration.promptsUserIfNeeded = false
workspace.open([url], withApplicationAt: app, configuration: configuration) { _, error in
    exit(error == nil ? 0 : 5)
}
DispatchQueue.main.asyncAfter(deadline: .now() + 20) { exit(5) }
RunLoop.main.run()
