import { getSystemProxyUrl } from "../../../utils/networkProxy"
import { NOT_PROVIDED } from "../constants"

const proxyAgentCache = new Map<string, unknown>()

/**
 * Normalizes an OpenAI-compatible base URL:
 * - trims whitespace
 * - strips trailing slashes
 * - strips a trailing `/chat/completions` so SDK/probe endpoints don't double it
 */
export function normalizeOpenAiCompatibleBaseUrl(baseUrl?: string): string {
	const trimmed = (baseUrl ?? "").trim().replace(/\/+$/, "")
	if (!trimmed) {
		return ""
	}
	return trimmed.replace(/\/chat\/completions$/i, "")
}

function extractRequestUrl(input: RequestInfo | URL): string {
	if (typeof input === "string") {
		return input
	}
	if (input instanceof URL) {
		return input.toString()
	}
	return input.url
}

function sanitizeHeaders(rawHeaders: HeadersInit | undefined, explicitHeaders?: Record<string, string>): Headers {
	const explicitKeys = new Set(Object.keys(explicitHeaders ?? {}).map((k) => k.toLowerCase()))
	const headers = new Headers(rawHeaders)

	const keysToDelete: string[] = []
	headers.forEach((_, key) => {
		const lower = key.toLowerCase()
		if (explicitKeys.has(lower)) {
			return
		}
		if (lower.startsWith("x-stainless-") || lower === "http-referer" || lower === "x-title") {
			keysToDelete.push(key)
		}
	})
	for (const key of keysToDelete) {
		headers.delete(key)
	}

	const auth = headers.get("authorization")
	if (auth !== null) {
		const trimmed = auth.trim()
		if (
			trimmed === `Bearer ${NOT_PROVIDED}` ||
			trimmed.toLowerCase() === "bearer" ||
			trimmed.toLowerCase() === "bearer "
		) {
			headers.delete("authorization")
		}
	}

	return headers
}

async function fetchViaSystemProxy(proxyUrl: string, input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
	const { ProxyAgent, fetch: undiciFetch } = await import("undici")
	let agent = proxyAgentCache.get(proxyUrl) as InstanceType<typeof ProxyAgent> | undefined
	if (!agent) {
		agent = new ProxyAgent(proxyUrl)
		proxyAgentCache.set(proxyUrl, agent)
	}
	const url = extractRequestUrl(input)
	return (await undiciFetch(url, {
		...(init as Record<string, unknown>),
		dispatcher: agent,
	} as Parameters<typeof undiciFetch>[1])) as unknown as Response
}

/**
 * Creates a `fetch` function for OpenAI-compatible endpoints that:
 * 1. Strips SDK telemetry/fingerprinting headers (`x-stainless-*`, `HTTP-Referer`, `X-Title`)
 *    unless explicitly configured by the user.
 * 2. Omits `Authorization: Bearer not-provided` when no API key is configured.
 * 3. Routes requests through the system / VS Code proxy (`HTTPS_PROXY`, `HTTP_PROXY`, `http.proxy`)
 *    while honoring `NO_PROXY`, even in production builds.
 */
export function createOpenAiCompatibleFetch(options?: { explicitHeaders?: Record<string, string> }): typeof fetch {
	const explicitHeaders = options?.explicitHeaders
	return async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
		const url = extractRequestUrl(input)
		const headers = sanitizeHeaders(
			init?.headers ?? (input instanceof Request ? input.headers : undefined),
			explicitHeaders,
		)
		const nextInit: RequestInit = { ...init, headers }

		const proxyUrl = getSystemProxyUrl(url)
		if (proxyUrl) {
			return fetchViaSystemProxy(proxyUrl, input, nextInit)
		}

		return globalThis.fetch(input, nextInit)
	}
}
