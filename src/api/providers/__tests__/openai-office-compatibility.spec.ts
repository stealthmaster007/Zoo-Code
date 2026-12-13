import { OpenAiHandler, resetOpenAiCompatibleCapabilities, testOpenAiConnection } from "../openai"
import { createOpenAiCompatibleFetch, normalizeOpenAiCompatibleBaseUrl } from "../utils/openai-compatible-fetch"
import { SlidingWindowLimiter, parseNextAccessTime, parseRateLimitHeaders, parseRetryAfter } from "../utils/rate-limit"
import { makeApiHandlerOptions } from "../../../test-utils/api"
import { collectStream } from "../../../test-utils/stream"

const mockCreate = vi.fn()

vi.mock("openai", () => {
	const mockConstructor = vi.fn().mockImplementation(function (options: { baseURL: string }) {
		return {
			baseURL: options.baseURL,
			chat: { completions: { create: mockCreate } },
			responses: { create: vi.fn() },
		}
	})
	return {
		__esModule: true,
		default: mockConstructor,
		AzureOpenAI: vi.fn(),
	}
})

describe("OpenAI-compatible office environment & qwen-agent parity", () => {
	beforeEach(() => {
		resetOpenAiCompatibleCapabilities()
		mockCreate.mockReset()
	})

	describe("normalizeOpenAiCompatibleBaseUrl", () => {
		it.each([
			["https://gateway.internal/v1/", "https://gateway.internal/v1"],
			["https://gateway.internal/v1/chat/completions", "https://gateway.internal/v1"],
			["  https://gateway.internal/v1/chat/completions/  ", "https://gateway.internal/v1"],
			["", ""],
		])("normalizes %s -> %s", (input, expected) => {
			expect(normalizeOpenAiCompatibleBaseUrl(input)).toBe(expected)
		})
	})

	describe("createOpenAiCompatibleFetch", () => {
		it("strips SDK fingerprinting headers, unrequested referer/title, and blank Authorization", async () => {
			const spyFetch = vi.fn().mockResolvedValue(new Response("{}", { status: 200 }))
			vi.stubGlobal("fetch", spyFetch)

			try {
				const officeFetch = createOpenAiCompatibleFetch({
					explicitHeaders: { "X-Office-Gateway": "allow" },
				})

				await officeFetch("https://gateway.internal/v1/chat/completions", {
					method: "POST",
					headers: {
						"Content-Type": "application/json",
						Authorization: "Bearer not-provided",
						"HTTP-Referer": "https://github.com/Zoo-Code-Org/Zoo-Code",
						"X-Title": "Zoo Code",
						"X-Stainless-Lang": "js",
						"X-Office-Gateway": "allow",
					},
				})

				expect(spyFetch).toHaveBeenCalledTimes(1)
				const sentHeaders = spyFetch.mock.calls[0][1].headers as Headers
				expect(sentHeaders.get("authorization")).toBeNull()
				expect(sentHeaders.get("http-referer")).toBeNull()
				expect(sentHeaders.get("x-title")).toBeNull()
				expect(sentHeaders.get("x-stainless-lang")).toBeNull()
				expect(sentHeaders.get("x-office-gateway")).toBe("allow")
			} finally {
				vi.unstubAllGlobals()
			}
		})
	})

	describe("session-memoized capability fallbacks", () => {
		it("retries without stream_options, chat_template_kwargs, parallel_tool_calls, and swaps max_completion_tokens -> max_tokens", async () => {
			mockCreate
				.mockRejectedValueOnce(Object.assign(new Error("Unknown field: stream_options"), { status: 400 }))
				.mockRejectedValueOnce(
					Object.assign(new Error("chat_template_kwargs is not supported"), { status: 422 }),
				)
				.mockRejectedValueOnce(
					Object.assign(new Error("parallel_tool_calls is not supported"), { status: 400 }),
				)
				.mockRejectedValueOnce(
					Object.assign(new Error("Unsupported parameter: max_completion_tokens"), { status: 400 }),
				)
				.mockResolvedValueOnce({
					choices: [{ message: { role: "assistant", content: "ok-from-json" } }],
					usage: { prompt_tokens: 10, completion_tokens: 2 },
				})

			const handler = new OpenAiHandler(
				makeApiHandlerOptions({
					openAiBaseUrl: "https://gateway.office.local/v1/chat/completions",
					openAiApiKey: "token",
					openAiModelId: "qwen3-coder",
					openAiThinking: "enabled",
					modelMaxTokens: 4096,
				}),
			)

			const chunks = await collectStream(
				handler.createMessage("sys", [{ role: "user", content: "hi" }], {
					taskId: "t1",
					tools: [
						{
							type: "function",
							function: {
								name: "read_file",
								description: "Read",
								parameters: { type: "object", properties: {} },
							},
						},
					],
				}),
			)

			expect(mockCreate).toHaveBeenCalledTimes(5)
			const finalCall = mockCreate.mock.calls[4][0]
			expect(finalCall).not.toHaveProperty("stream_options")
			expect(finalCall).not.toHaveProperty("chat_template_kwargs")
			expect(finalCall).not.toHaveProperty("parallel_tool_calls")
			expect(finalCall).not.toHaveProperty("max_completion_tokens")
			expect(finalCall.max_tokens).toBe(4096)
			expect(chunks).toContainEqual({ type: "text", text: "ok-from-json" })
		})
	})

	describe("testOpenAiConnection", () => {
		it("probes chat completions (falling back when chat_template_kwargs is rejected) and reads /models contextWindow", async () => {
			const spyFetch = vi
				.fn()
				.mockResolvedValueOnce(
					new Response(JSON.stringify({ error: "Unknown field chat_template_kwargs" }), { status: 400 }),
				)
				.mockResolvedValueOnce(
					new Response(
						JSON.stringify({
							choices: [{ message: { content: "ready" } }],
						}),
						{ status: 200, headers: { "content-type": "application/json" } },
					),
				)
				.mockResolvedValueOnce(
					new Response(
						JSON.stringify({
							data: [{ id: "qwen3-32b", max_model_len: 32768 }],
						}),
						{ status: 200, headers: { "content-type": "application/json" } },
					),
				)
			vi.stubGlobal("fetch", spyFetch)

			try {
				const result = await testOpenAiConnection({
					openAiBaseUrl: "https://gateway.office.local/v1/chat/completions",
					openAiModelId: "qwen3-32b",
					openAiCustomModelInfo: {
						contextWindow: 128_000,
						supportsPromptCache: false,
					},
				})

				expect(result.ok).toBe(true)
				expect(result.reply).toBe("ready")
				expect(result.model).toBe("qwen3-32b")
				expect(result.contextWindow).toBe(32768)
				expect(result.modelsAvailable).toBe(true)
				expect(result.contextWarning).toContain("32,768")
			} finally {
				vi.unstubAllGlobals()
			}
		})
	})

	describe("rate-limit utilities", () => {
		it("parses Retry-After, DashScope nextAccessTime, and x-ratelimit-* headers", () => {
			expect(parseRetryAfter("2.5")).toBe(2500)

			const futureIso = new Date(Date.now() + 15_000).toISOString()
			const parsed = parseNextAccessTime(JSON.stringify({ nextAccessTime: futureIso }))
			expect(parsed).toBeGreaterThan(10_000)

			const headers = new Headers({
				"x-ratelimit-limit-requests": "60",
				"x-ratelimit-remaining-requests": "58",
				"x-ratelimit-reset-requests": "30",
			})
			const info = parseRateLimitHeaders(headers)
			expect(info?.requests?.limit).toBe(60)
			expect(info?.requests?.remaining).toBe(58)
			expect(info?.requests?.resetAt).toBeGreaterThan(Date.now())
		})

		it("tracks sliding window counts", async () => {
			const limiter = new SlidingWindowLimiter(5, 60_000)
			await limiter.acquire()
			await limiter.acquire()
			expect(limiter.recentCount()).toBe(2)
		})
	})
})
