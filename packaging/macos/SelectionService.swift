import AppKit

final class SelectionService: NSObject {
    let python: URL

    init(python: URL) {
        self.python = python
    }

    @objc(maskSelection:userData:error:)
    func maskSelection(_ pasteboard: NSPasteboard, userData: String?,
                       error errorMessage: AutoreleasingUnsafeMutablePointer<NSString?>?) {
        guard let original = pasteboard.string(forType: .string), !original.isEmpty,
              original.utf8.count <= 400_000 else {
            errorMessage?.pointee = "Выберите текст длиной до 100 000 символов."
            return
        }
        let process = Process()
        process.executableURL = python
        process.arguments = ["-I", "-B", "-m", "privacy_gateway.selection"]
        let input = Pipe()
        let output = Pipe()
        process.standardInput = input
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        let timeout = DispatchWorkItem {
            if process.isRunning { process.terminate() }
        }
        defer { timeout.cancel() }
        do {
            try process.run()
            DispatchQueue.global().asyncAfter(deadline: .now() + 55, execute: timeout)
            try input.fileHandleForWriting.write(contentsOf: Data(original.utf8))
            try input.fileHandleForWriting.close()
            let data = try output.fileHandleForReading.readToEnd() ?? Data()
            process.waitUntilExit()
            guard process.terminationStatus == 0, !data.isEmpty,
                  let masked = String(data: data, encoding: .utf8) else {
                errorMessage?.pointee = "Проверка не завершена. Откройте Local Privacy и проверьте состояние модели."
                return
            }
            pasteboard.clearContents()
            if !pasteboard.setString(masked, forType: .string) {
                errorMessage?.pointee = "Приложение не смогло заменить выделенный текст."
            }
        } catch {
            if process.isRunning { process.terminate() }
            errorMessage?.pointee = "Не удалось вызвать локальную проверку выделения."
        }
    }
}
