import * as path from "path"
import * as vscode from "vscode"

import {
	checkFilePrivacyPolicy,
	findSensitiveFileInCommand,
	isPathBlockedOutsideWorkspace,
	isSensitiveFile,
} from "../filePolicy"

vi.mock("vscode", () => ({
	workspace: {
		workspaceFolders: [{ uri: { fsPath: "/workspace" } }],
	},
}))

vi.mock("../../../utils/pathUtils", () => ({
	isPathOutsideWorkspace: vi.fn((p: string) => {
		const abs = path.resolve(p)
		return !(abs === "/workspace" || abs.startsWith("/workspace/"))
	}),
	isRealPathOutsideWorkspace: vi.fn(async (p: string) => {
		const abs = path.resolve(p)
		return !(abs === "/workspace" || abs.startsWith("/workspace/"))
	}),
}))

describe("filePolicy (qwen-agent privacy controls)", () => {
	it.each([
		[".env", true],
		[".env.local", true],
		[".env.production", true],
		[".npmrc", true],
		[".netrc", true],
		[".pgpass", true],
		[".git-credentials", true],
		["id_rsa", true],
		["id_ed25519", true],
		["server.pem", true],
		["private.key", true],
		["keystore.jks", true],
		["credentials.json", true],
		["app.secrets.yaml", true],
		["src/index.ts", false],
		["README.md", false],
		["package.json", false],
	])("isSensitiveFile(%s) === %s", (filePath, expected) => {
		expect(isSensitiveFile(filePath)).toBe(expected)
	})

	it("blocks sensitive files by default and allows them when allowSensitiveFiles is true", async () => {
		const blocked = await checkFilePrivacyPolicy("/workspace/.env")
		expect(blocked.allowed).toBe(false)
		expect(blocked.reason).toBe("sensitive")

		const allowed = await checkFilePrivacyPolicy("/workspace/.env", { allowSensitiveFiles: true })
		expect(allowed.allowed).toBe(true)
	})

	it("blocks outside-workspace paths by default and allows them when allowOutsideWorkspace is true", async () => {
		expect(await isPathBlockedOutsideWorkspace("/etc/passwd", false)).toBe(true)
		expect(await isPathBlockedOutsideWorkspace("/etc/passwd", true)).toBe(false)

		const blocked = await checkFilePrivacyPolicy("/etc/passwd")
		expect(blocked.allowed).toBe(false)
		expect(blocked.reason).toBe("outsideWorkspace")

		const allowed = await checkFilePrivacyPolicy("/etc/passwd", { allowOutsideWorkspace: true })
		expect(allowed.allowed).toBe(true)
	})

	it("falls back to cwd containment when vscode.workspace.workspaceFolders is empty", async () => {
		const prevFolders = vscode.workspace.workspaceFolders
		Object.defineProperty(vscode.workspace, "workspaceFolders", { value: [], configurable: true })
		try {
			expect(await isPathBlockedOutsideWorkspace("/test/ws/src/app.ts", false, "/test/ws")).toBe(false)
			expect(await isPathBlockedOutsideWorkspace("/test/other/secret.ts", false, "/test/ws")).toBe(true)
		} finally {
			Object.defineProperty(vscode.workspace, "workspaceFolders", { value: prevFolders, configurable: true })
		}
	})

	it("detects sensitive files read via common shell commands", () => {
		expect(findSensitiveFileInCommand("cat .env", false)).toBe(".env")
		expect(findSensitiveFileInCommand("cat /workspace/.env.local", false)).toBe("/workspace/.env.local")
		expect(findSensitiveFileInCommand("grep -n FOO credentials.json", false)).toBe("credentials.json")
		expect(findSensitiveFileInCommand("cat src/app.ts", false)).toBeUndefined()
		expect(findSensitiveFileInCommand("cat .env", true)).toBeUndefined()
	})
})
