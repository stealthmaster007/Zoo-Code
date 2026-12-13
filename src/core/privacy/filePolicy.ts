import * as path from "path"
import * as vscode from "vscode"

import { DEFAULT_ALLOW_OUTSIDE_WORKSPACE, DEFAULT_ALLOW_SENSITIVE_FILES } from "@roo-code/types"

import * as pathUtils from "../../utils/pathUtils"

/**
 * Files that usually hold credentials. They are never sent to the model by
 * default (the model server may be remote); writes to create templates are
 * handled explicitly by callers that allow them.
 */
export const SENSITIVE_PATTERNS = [
	/^\.env(\..*)?$/i,
	/^\.(npmrc|netrc|pgpass|git-credentials)$/i,
	/^id_(rsa|dsa|ecdsa|ed25519)$/i,
	/\.(pem|key|pfx|p12|keystore|jks)$/i,
	/(^|[-_.])(credentials|secrets?)(\.(json|ya?ml|txt))?$/i,
]

export function isSensitiveFile(filePath: string): boolean {
	const name = path.basename(filePath)
	return SENSITIVE_PATTERNS.some((re) => re.test(name))
}

export interface FilePrivacyPolicyOptions {
	allowSensitiveFiles?: boolean
	allowOutsideWorkspace?: boolean
	/** Fallback workspace root when VS Code workspaceFolders is unset (e.g., headless/unit tests). */
	cwd?: string
	/** When true (e.g. write_to_file creating a template), allow sensitive filenames if inside workspace. */
	allowSensitiveWrite?: boolean
}

export interface FilePrivacyCheckResult {
	allowed: boolean
	reason?: "sensitive" | "outsideWorkspace"
	message?: string
}

export interface PrivacyStateLike {
	allowSensitiveFiles?: boolean
	allowOutsideWorkspace?: boolean
}

export interface TaskPrivacySource {
	cwd?: string
	providerRef?: { deref(): { getState(): Promise<PrivacyStateLike | undefined> } | undefined }
}

export async function getTaskFilePrivacyOptions(
	task: TaskPrivacySource,
	overrides?: Partial<FilePrivacyPolicyOptions>,
): Promise<FilePrivacyPolicyOptions> {
	const state = await task.providerRef
		?.deref?.()
		?.getState?.()
		.catch(() => undefined)
	return {
		allowSensitiveFiles: state?.allowSensitiveFiles ?? DEFAULT_ALLOW_SENSITIVE_FILES,
		allowOutsideWorkspace: state?.allowOutsideWorkspace ?? DEFAULT_ALLOW_OUTSIDE_WORKSPACE,
		cwd: task.cwd,
		...overrides,
	}
}

function isInsideRoot(targetPath: string, rootPath: string): boolean {
	const absTarget = path.resolve(targetPath)
	const absRoot = path.resolve(rootPath)
	const rel = path.relative(absRoot, absTarget)
	return rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel))
}

/**
 * Checks whether an absolute path is outside the workspace, including symlink
 * resolution when realpath containment is available.
 */
export async function isPathBlockedOutsideWorkspace(
	absolutePath: string,
	allowOutsideWorkspace: boolean = DEFAULT_ALLOW_OUTSIDE_WORKSPACE,
	cwd?: string,
): Promise<boolean> {
	if (allowOutsideWorkspace) {
		return false
	}

	const workspaceFolders = Object.keys(vscode).includes("workspace") ? vscode.workspace?.workspaceFolders : undefined
	const hasWorkspaceFolders = Boolean(workspaceFolders && workspaceFolders.length > 0)
	if (!hasWorkspaceFolders && cwd) {
		return !isInsideRoot(absolutePath, cwd)
	}

	if (pathUtils.isPathOutsideWorkspace(absolutePath)) {
		return true
	}

	if (
		Object.keys(pathUtils).includes("isRealPathOutsideWorkspace") &&
		typeof pathUtils.isRealPathOutsideWorkspace === "function" &&
		hasWorkspaceFolders
	) {
		return pathUtils.isRealPathOutsideWorkspace(absolutePath)
	}

	return false
}

/**
 * Evaluates workspace containment and credential-file privacy policy for a path.
 */
export async function checkFilePrivacyPolicy(
	absolutePath: string,
	options: FilePrivacyPolicyOptions = {},
): Promise<FilePrivacyCheckResult> {
	const allowOutside = options.allowOutsideWorkspace ?? DEFAULT_ALLOW_OUTSIDE_WORKSPACE
	const allowSensitive = options.allowSensitiveFiles ?? DEFAULT_ALLOW_SENSITIVE_FILES

	if (await isPathBlockedOutsideWorkspace(absolutePath, allowOutside, options.cwd)) {
		return {
			allowed: false,
			reason: "outsideWorkspace",
			message: `Path "${absolutePath}" is outside the workspace. Enable "Allow access outside workspace" in settings if you intend to allow that.`,
		}
	}

	if (!options.allowSensitiveWrite && !allowSensitive && isSensitiveFile(absolutePath)) {
		return {
			allowed: false,
			reason: "sensitive",
			message: `Refusing to read ${path.basename(absolutePath)}: it looks like a credential file. Enable "Allow reading sensitive files" in settings if the model really needs it.`,
		}
	}

	return { allowed: true }
}

/**
 * Checks whether a shell command tries to read a sensitive file via common file-reading commands.
 */
export function findSensitiveFileInCommand(command: string, allowSensitiveFiles: boolean): string | undefined {
	if (allowSensitiveFiles) {
		return undefined
	}

	const parts = command.trim().split(/\s+/)
	if (parts.length < 2) {
		return undefined
	}

	const baseCommand = parts[0].toLowerCase()
	const fileReadingCommands = [
		"cat",
		"less",
		"more",
		"head",
		"tail",
		"grep",
		"awk",
		"sed",
		"get-content",
		"gc",
		"type",
		"select-string",
		"sls",
	]

	if (!fileReadingCommands.includes(baseCommand)) {
		return undefined
	}

	for (let i = 1; i < parts.length; i++) {
		const arg = parts[i].replace(/^['"]|['"]$/g, "")
		const isDosSwitch = arg.startsWith("/") && !arg.slice(1).includes("/")
		if (!arg || arg.startsWith("-") || isDosSwitch || arg.includes(":")) {
			continue
		}
		if (isSensitiveFile(arg)) {
			return arg
		}
	}

	return undefined
}
