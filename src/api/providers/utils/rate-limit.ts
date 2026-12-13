/**
 * Client-side pacing and retry utilities for OpenAI-compatible gateways,
 * ported from qwen-agent's rateLimit.ts and rate-limit header parser.
 */

import { createAbortError } from "./abort-signal"

const MONTHS: Record<string, number> = {
	jan: 0,
	feb: 1,
	mar: 2,
	apr: 3,
	may: 4,
	jun: 5,
	jul: 6,
	aug: 7,
	sep: 8,
	oct: 9,
	nov: 10,
	dec: 11,
}

export const MAX_RETRY_WAIT_MS = 60_000
export const MAX_RATE_LIMIT_RETRIES = 2

export function parseRetryAfter(value: string | null | undefined): number | undefined {
	if (!value) {
		return undefined
	}
	const trimmed = value.trim()
	if (/^\d+(\.\d+)?$/.test(trimmed)) {
		return Math.round(Number(trimmed) * 1000)
	}
	const at = Date.parse(trimmed)
	return Number.isNaN(at) ? undefined : Math.max(0, at - Date.now())
}

export function parseLooseDate(value: string): number | undefined {
	const direct = Date.parse(value)
	if (!Number.isNaN(direct)) {
		return direct
	}
	const m = /^(\d{4})-([A-Za-z]{3})-(\d{1,2})[ T](\d{2}):(\d{2}):(\d{2})\s*([+-]\d{4})?(?:\s*UTC)?$/.exec(
		value.trim(),
	)
	if (!m) {
		return undefined
	}
	const month = MONTHS[m[2].toLowerCase()]
	if (month === undefined) {
		return undefined
	}
	const offset = m[7] ?? "+0000"
	const sign = offset.startsWith("-") ? -1 : 1
	const offsetMinutes = Number(offset.slice(1, 3)) * 60 + Number(offset.slice(3, 5))
	return Date.UTC(+m[1], month, +m[3], +m[4], +m[5], +m[6]) - sign * offsetMinutes * 60_000
}

export function parseNextAccessTime(body: string): number | undefined {
	let raw: unknown
	try {
		const json = JSON.parse(body) as {
			nextAccessTime?: unknown
			next_access_time?: unknown
			error?: { nextAccessTime?: unknown }
		}
		raw = json?.nextAccessTime ?? json?.next_access_time ?? json?.error?.nextAccessTime
	} catch {
		// Fall through to text pattern.
	}
	if (typeof raw === "number" && Number.isFinite(raw)) {
		return Math.max(0, (raw > 1e12 ? raw : raw * 1000) - Date.now())
	}
	if (typeof raw === "string") {
		const at = parseLooseDate(raw)
		if (at !== undefined) {
			return Math.max(0, at - Date.now())
		}
	}
	const m = /after\s+(\d{4}-[A-Za-z]{3}-\d{1,2}[ T]\d{2}:\d{2}:\d{2}(?:[+-]\d{4})?(?: UTC)?)/.exec(body)
	if (m) {
		const at = parseLooseDate(m[1])
		if (at !== undefined) {
			return Math.max(0, at - Date.now())
		}
	}
	return undefined
}

export function retryDelayMs(
	status: number,
	retryAfterHeader: string | null | undefined,
	body: string,
	attempt: number,
): number {
	const header = parseRetryAfter(retryAfterHeader)
	if (header !== undefined) {
		return header
	}
	const stated = parseNextAccessTime(body)
	if (stated !== undefined) {
		return stated
	}
	return status === 429 ? 1000 * 2 ** attempt : 1000 * (attempt + 1)
}

export function sleepWithSignal(ms: number, signal?: AbortSignal): Promise<void> {
	if (ms <= 0) {
		return Promise.resolve()
	}
	if (signal?.aborted) {
		return Promise.reject(createAbortError("OpenAI"))
	}
	return new Promise((resolve, reject) => {
		const abort = () => {
			clearTimeout(timer)
			reject(createAbortError("OpenAI"))
		}
		const timer = setTimeout(() => {
			signal?.removeEventListener("abort", abort)
			resolve()
		}, ms)
		signal?.addEventListener("abort", abort, { once: true })
	})
}

export class SlidingWindowLimiter {
	private stamps: number[] = []

	constructor(
		readonly limit: number,
		readonly windowMs = 60_000,
	) {}

	async acquire(signal?: AbortSignal, onWait?: (waitMs: number) => void): Promise<void> {
		if (!this.limit || this.limit <= 0) {
			return
		}
		for (;;) {
			const now = Date.now()
			this.stamps = this.stamps.filter((at) => now - at < this.windowMs)
			if (this.stamps.length < this.limit) {
				this.stamps.push(now)
				return
			}
			const waitMs = this.windowMs - (now - this.stamps[0]) + 10
			onWait?.(waitMs)
			await sleepWithSignal(waitMs, signal)
		}
	}

	recentCount(): number {
		const now = Date.now()
		this.stamps = this.stamps.filter((at) => now - at < this.windowMs)
		return this.stamps.length
	}
}

interface LimiterEntry {
	key: string
	limiter: SlidingWindowLimiter
}

let shared: LimiterEntry | undefined

export function limiterFor(url: string, limit: number): SlidingWindowLimiter {
	let origin = url
	try {
		origin = new URL(url).origin
	} catch {
		// Keep raw URL when unparseable.
	}
	const key = `${origin}|${limit}`
	if (!shared || shared.key !== key) {
		shared = { key, limiter: new SlidingWindowLimiter(limit) }
	}
	return shared.limiter
}

export interface RateLimitWindow {
	limit?: number
	remaining?: number
	resetAt?: number
}

export interface RateLimitInfo {
	requests?: RateLimitWindow
	tokens?: RateLimitWindow
}

const DURATION_RESET = /^(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s)?(?:(\d+(?:\.\d+)?)ms)?$/i

export function parseRateLimitReset(raw: string, now = Date.now()): number | undefined {
	const value = raw.trim().replace(/,/g, "")
	if (!value) {
		return undefined
	}
	const plain = Number(value)
	if (Number.isFinite(plain)) {
		if (plain > 1e12) {
			return Math.round(plain)
		}
		if (plain > 1e9) {
			return Math.round(plain * 1000)
		}
		return now + Math.round(plain * 1000)
	}
	const m = DURATION_RESET.exec(value)
	if (m && (m[1] || m[2] || m[3] || m[4])) {
		const ms = (Number(m[1] ?? 0) * 3600 + Number(m[2] ?? 0) * 60 + Number(m[3] ?? 0)) * 1000 + Number(m[4] ?? 0)
		return now + Math.round(ms)
	}
	const at = parseLooseDate(value) ?? Date.parse(value)
	return Number.isNaN(at) ? undefined : at
}

function headerNumber(headers: Headers, names: string[]): number | undefined {
	for (const name of names) {
		const raw = headers.get(name)
		if (raw === null || raw.trim() === "") {
			continue
		}
		const n = Number(raw.trim().replace(/,/g, ""))
		if (Number.isFinite(n) && n >= 0) {
			return Math.floor(n)
		}
	}
	return undefined
}

function headerReset(headers: Headers, names: string[]): number | undefined {
	for (const name of names) {
		const raw = headers.get(name)
		if (raw === null || raw.trim() === "") {
			continue
		}
		const at = parseRateLimitReset(raw)
		if (at !== undefined) {
			return at
		}
	}
	return undefined
}

export function parseRateLimitHeaders(headers: Headers): RateLimitInfo | undefined {
	const read = (kind: "requests" | "tokens"): RateLimitWindow | undefined => {
		const limit = headerNumber(headers, [`x-ratelimit-limit-${kind}`, `x-ratelimit-${kind}-limit`])
		const remaining = headerNumber(headers, [`x-ratelimit-remaining-${kind}`, `x-ratelimit-${kind}-remaining`])
		const resetAt = headerReset(headers, [`x-ratelimit-reset-${kind}`, `x-ratelimit-${kind}-reset`])
		if (limit === undefined && remaining === undefined && resetAt === undefined) {
			return undefined
		}
		return { limit, remaining, resetAt }
	}
	const requests = read("requests")
	const tokens = read("tokens")
	return requests || tokens ? { requests, tokens } : undefined
}
