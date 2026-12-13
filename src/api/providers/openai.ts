import { Anthropic } from "@anthropic-ai/sdk"
import OpenAI, { AzureOpenAI } from "openai"
import axios from "axios"

import {
	type ModelInfo,
	type OpenAiConnectionProbeResult,
	providerIdentifiers,
	azureOpenAiDefaultApiVersion,
	isAzureAiInferenceBaseUrl,
	isAzureOpenAiBaseUrl,
	openAiModelInfoSaneDefaults,
	DEEP_SEEK_DEFAULT_TEMPERATURE,
	DEFAULT_OPEN_AI_STRICT_TOOL_SCHEMAS,
	OPENAI_AZURE_AI_INFERENCE_PATH,
	parseOpenAiExtraBody,
} from "@roo-code/types"

import type { ApiHandlerOptions } from "../../shared/api"

import { TagMatcher } from "../../utils/tag-matcher"

import { convertToOpenAiMessages } from "../transform/openai-format"
import { sanitizeSurrogates } from "../transform/sanitize-surrogates"
import { convertToR1Format } from "../transform/r1-format"
import { isOSeriesModelId } from "./utils/is-o-series-model"
import { buildResponsesRequest } from "./utils/openai-compatible-responses"
import { resolveOpenAiCompatibleMaxTokens } from "./utils/openai-compatible-max-tokens"
import { processResponsesApiStream, createUsageNormalizer } from "../transform/responses-api-stream"
import { ApiStream, ApiStreamUsageChunk } from "../transform/stream"
import { assertResponsesApiSuccess } from "../transform/responses-api-error"
import {
	readResponsesReasoningItem,
	responsesReasoningScope,
	type ScopedResponsesReasoningItem,
} from "../transform/responses-api-reasoning"
import { OutputTokenLimitError } from "./utils/output-token-limit-error"
import { getModelParams } from "../transform/model-params"

import { NOT_PROVIDED } from "./constants"
import { BaseProvider } from "./base-provider"
import type { SingleCompletionHandler, ApiHandlerCreateMessageMetadata, CompletePromptOptions } from "../index"
import { handleOpenAIError } from "./utils/error-handler"
import { applyThoughtSignatures, thoughtSignatureOrigin, ThoughtSignatureReader } from "./utils/thought-signature"
import { extractReasoningFromDelta } from "./utils/extract-reasoning"
import {
	bridgeExternalAbortSignal,
	createAbortError,
	isRequestAborted,
	hasUsableTimeout,
	toSdkTimeoutMs,
} from "./utils/abort-signal"
import { createOpenAiCompatibleFetch, normalizeOpenAiCompatibleBaseUrl } from "./utils/openai-compatible-fetch"
import {
	MAX_RATE_LIMIT_RETRIES,
	MAX_RETRY_WAIT_MS,
	limiterFor,
	parseNextAccessTime,
	retryDelayMs,
	sleepWithSignal,
} from "./utils/rate-limit"
import { getSystemProxyUrl } from "../../utils/networkProxy"

function isAzureV1BaseUrl(baseUrl?: string): boolean {
	try {
		return /\/openai\/v1\/?$/.test(new URL(baseUrl ?? "").pathname)
	} catch {
		return false
	}
}

/** Session-memoized endpoint+model capability fallbacks (ported from qwen-agent). */
const reasoningUnsupported = new Set<string>()
const thinkingUnsupported = new Set<string>()
const usageUnsupported = new Set<string>()
const maxCompletionTokensUnsupported = new Set<string>()
const parallelToolCallsUnsupported = new Set<string>()
const strictToolsUnsupported = new Set<string>()
const observedContextWindows = new Map<string, number>()

export function resetOpenAiCompatibleCapabilities(): void {
	reasoningUnsupported.clear()
	thinkingUnsupported.clear()
	usageUnsupported.clear()
	maxCompletionTokensUnsupported.clear()
	parallelToolCallsUnsupported.clear()
	strictToolsUnsupported.clear()
	observedContextWindows.clear()
}

function capabilityKey(baseUrl: string | undefined, modelId: string): string {
	return `${normalizeOpenAiCompatibleBaseUrl(baseUrl || "https://api.openai.com/v1").toLowerCase()}|${modelId}`
}

function extractErrorStatusAndBody(error: unknown): { status?: number; body: string } {
	if (!error || typeof error !== "object") {
		return { body: String(error ?? "") }
	}
	const err = error as {
		status?: unknown
		statusCode?: unknown
		message?: unknown
		error?: unknown
		headers?: unknown
	}
	const status =
		typeof err.status === "number" ? err.status : typeof err.statusCode === "number" ? err.statusCode : undefined
	const parts: string[] = []
	if (typeof err.message === "string") {
		parts.push(err.message)
	}
	if (err.error) {
		try {
			parts.push(typeof err.error === "string" ? err.error : JSON.stringify(err.error))
		} catch {
			// ignore stringify errors
		}
	}
	return { status, body: parts.join(" ") }
}

function readHeaderValue(headers: unknown, name: string): string | undefined {
	if (!headers || typeof headers !== "object") {
		return undefined
	}
	if (typeof (headers as Headers).get === "function") {
		return (headers as Headers).get(name) ?? undefined
	}
	const record = headers as Record<string, unknown>
	for (const [key, value] of Object.entries(record)) {
		if (key.toLowerCase() === name.toLowerCase() && typeof value === "string") {
			return value
		}
	}
	return undefined
}

function isCapabilityStatus(status: number | undefined): boolean {
	return status === 400 || status === 404 || status === 422
}

function isReasoningRejection(status: number | undefined, body: string): boolean {
	return isCapabilityStatus(status) && /reasoning|thinking|effort|max_thinking_tokens/i.test(body)
}

function isThinkingRejection(status: number | undefined, body: string): boolean {
	return isCapabilityStatus(status) && /chat_template_kwargs|enable_thinking/i.test(body)
}

function isUsageRejection(status: number | undefined, body: string): boolean {
	return isCapabilityStatus(status) && /stream_options|include_usage/i.test(body)
}

function isMaxCompletionTokensRejection(status: number | undefined, body: string): boolean {
	return isCapabilityStatus(status) && /max_completion_tokens/i.test(body)
}

function isParallelToolCallsRejection(status: number | undefined, body: string): boolean {
	return isCapabilityStatus(status) && /parallel_tool_calls/i.test(body)
}

function isStrictToolRejection(status: number | undefined, body: string): boolean {
	return isCapabilityStatus(status) && /strict|additionalProperties/i.test(body)
}

function isAsyncIterableStream<T>(value: unknown): value is AsyncIterable<T> {
	return Boolean(value && typeof value === "object" && Symbol.asyncIterator in value)
}

type OpenAiUsage =
	| {
			prompt_tokens?: number
			completion_tokens?: number
			cache_creation_input_tokens?: number
			cache_read_input_tokens?: unknown
			prompt_tokens_details?: { cached_tokens?: unknown } | null
	  }
	| null
	| undefined

// TODO: Rename this to OpenAICompatibleHandler. Also, I think the
// `OpenAINativeHandler` can subclass from this, since it's obviously
// compatible with the OpenAI API. We can also rename it to `OpenAIHandler`.
export class OpenAiHandler extends BaseProvider implements SingleCompletionHandler {
	protected options: ApiHandlerOptions
	protected client: OpenAI
	readonly requiresThoughtSignatureDrain = true
	private readonly providerName = "OpenAI"
	private thoughtSignatureReader: ThoughtSignatureReader | undefined
	private signatureOrigin: string | undefined
	private readonly extraBody: Record<string, unknown>
	private responsesReasoning: OpenAI.Responses.ResponseReasoningItem[] = []

	constructor(options: ApiHandlerOptions) {
		super()
		this.options = options
		this.extraBody = parseOpenAiExtraBody(options.openAiExtraBody).data

		const rawBaseUrl = this.options.openAiBaseUrl || "https://api.openai.com/v1"
		const isAzureAiInference = this._isAzureAiInference(this.options.openAiBaseUrl)
		const isAzureOpenAi = isAzureOpenAiBaseUrl(this.options.openAiBaseUrl, options.openAiUseAzure)
		const isAzureV1 = isAzureV1BaseUrl(rawBaseUrl)
		const baseURL =
			isAzureV1 || isAzureAiInference || isAzureOpenAi
				? rawBaseUrl.trim()
				: normalizeOpenAiCompatibleBaseUrl(rawBaseUrl) || "https://api.openai.com/v1"
		const apiKey = this.options.openAiApiKey?.trim() || NOT_PROVIDED
		const headers = {
			...(this.options.openAiHeaders || {}),
		}
		const customFetch = createOpenAiCompatibleFetch({ explicitHeaders: this.options.openAiHeaders })
		if (isAzureAiInference && this.options.openAiUseResponsesApi) {
			throw new Error(
				"Responses API requires an /openai/v1 base URL for Azure AI Inference. Update the Base URL or disable Use Responses API.",
			)
		}
		if (isAzureV1 || (isAzureOpenAi && this.options.openAiUseResponsesApi && !this.options.azureApiVersion)) {
			// Azure's v1 API supports Responses without a dated api-version parameter.
			const responsesBaseURL = isAzureV1
				? baseURL
				: `${baseURL.replace(/\/openai\/?$/i, "").replace(/\/$/, "")}/openai/v1`
			this.client = new OpenAI({
				baseURL: responsesBaseURL,
				apiKey,
				defaultHeaders: headers,
				timeout: this.timeoutMs,
				fetch: customFetch,
			})
		} else if (isAzureAiInference) {
			// Azure AI Inference Service (e.g., for DeepSeek) uses a different path structure
			this.client = new OpenAI({
				baseURL,
				apiKey,
				defaultHeaders: headers,
				defaultQuery: { "api-version": this.options.azureApiVersion || "2024-05-01-preview" },
				timeout: this.timeoutMs,
				fetch: customFetch,
			})
		} else if (isAzureOpenAi) {
			// Azure API shape slightly differs from the core API shape:
			// https://github.com/openai/openai-node?tab=readme-ov-file#microsoft-azure-openai
			const azureBaseURL = `${baseURL.replace(/\/openai\/?$/i, "").replace(/\/$/, "")}/openai`
			this.client = new AzureOpenAI({
				baseURL: azureBaseURL,
				apiKey,
				apiVersion: this.options.azureApiVersion || azureOpenAiDefaultApiVersion,
				defaultHeaders: headers,
				timeout: this.timeoutMs,
				fetch: customFetch,
			})
		} else {
			this.client = new OpenAI({
				baseURL,
				apiKey,
				defaultHeaders: headers,
				timeout: this.timeoutMs,
				fetch: customFetch,
			})
		}
	}

	override async *createMessage(
		systemPrompt: string,
		messages: Anthropic.Messages.MessageParam[],
		metadata?: ApiHandlerCreateMessageMetadata,
	): ApiStream {
		// Each generator owns its reader. An older usage drain cannot change the current signature.
		const signatureReader = new ThoughtSignatureReader()
		this.thoughtSignatureReader = signatureReader
		const signatureOrigin = thoughtSignatureOrigin(
			this.options.openAiBaseUrl || "https://api.openai.com/v1",
			this.options.openAiModelId ?? "",
		)
		this.signatureOrigin = signatureOrigin
		const modelId = this.options.openAiModelId ?? ""
		// Opt-in Responses API path: some OpenAI-compatible endpoints (e.g. Azure
		// OpenAI deployments of reasoning models behind corporate gateways) reject
		// `reasoning_effort` combined with function tools on /chat/completions and
		// require /responses instead.
		if (this.options.openAiUseResponsesApi) {
			yield* this.handleResponsesApiMessage(systemPrompt, messages, metadata)
			return
		}

		const { info: modelInfo, reasoning } = this.getModel()
		const modelUrl = this.options.openAiBaseUrl ?? ""
		const isAzureAiInference = this._isAzureAiInference(modelUrl)
		const deepseekReasoner = this.usesR1Format(modelId)

		if (isOSeriesModelId(modelId)) {
			yield* this.handleO3FamilyMessage(modelId, systemPrompt, messages, metadata)
			return
		}

		let systemMessage: OpenAI.Chat.ChatCompletionSystemMessageParam = {
			role: "system",
			// Sanitize lone UTF-16 surrogates: providers validating the JSON body
			// (e.g. DeepSeek) reject the whole request otherwise. See #461.
			content: sanitizeSurrogates(systemPrompt),
		}

		if (this.options.openAiStreamingEnabled ?? true) {
			let convertedMessages

			if (deepseekReasoner) {
				convertedMessages = convertToR1Format([{ role: "user", content: systemPrompt }, ...messages])
			} else {
				if (modelInfo.supportsPromptCache) {
					systemMessage = {
						role: "system",
						content: [
							{
								type: "text",
								text: sanitizeSurrogates(systemPrompt),
								// @ts-ignore-next-line
								cache_control: { type: "ephemeral" },
							},
						],
					}
				}

				convertedMessages = [systemMessage, ...convertToOpenAiMessages(messages)]

				if (modelInfo.supportsPromptCache) {
					// Note: the following logic is copied from openrouter:
					// Add cache_control to the last two user messages
					// (note: this works because we only ever add one user message at a time, but if we added multiple we'd need to mark the user message before the last assistant message)
					const lastTwoUserMessages = convertedMessages.filter((msg) => msg.role === "user").slice(-2)

					lastTwoUserMessages.forEach((msg) => {
						if (typeof msg.content === "string") {
							msg.content = [{ type: "text", text: msg.content }]
						}

						if (Array.isArray(msg.content)) {
							// NOTE: this is fine since env details will always be added at the end. but if it weren't there, and the user added a image_url type message, it would pop a text part before it and then move it after to the end.
							let lastTextPart = msg.content.filter((part) => part.type === "text").pop()

							if (!lastTextPart) {
								lastTextPart = { type: "text", text: "..." }
								msg.content.push(lastTextPart)
							}

							// @ts-ignore-next-line
							lastTextPart["cache_control"] = { type: "ephemeral" }
						}
					})
				}
			}

			const isGrokXAI = this._isGrokXAI(this.options.openAiBaseUrl)
			const capKey = capabilityKey(this.options.openAiBaseUrl, modelId)
			const allowStrictFallback = this.options.openAiStrictToolSchemas === undefined

			const buildStreamingRequest = () => {
				const useStrictTools =
					this.options.openAiStrictToolSchemas !== undefined
						? this.options.openAiStrictToolSchemas
						: !strictToolsUnsupported.has(capKey) && DEFAULT_OPEN_AI_STRICT_TOOL_SCHEMAS

				const thinkingExtras: Record<string, unknown> = {}
				if (
					this.options.openAiThinking &&
					this.options.openAiThinking !== "auto" &&
					!thinkingUnsupported.has(capKey)
				) {
					thinkingExtras.chat_template_kwargs = {
						enable_thinking: this.options.openAiThinking === "enabled",
					}
				}
				if (
					(this.options.openAiMaxThinkingTokens ?? 0) > 0 &&
					this.options.openAiThinking !== "disabled" &&
					!reasoningUnsupported.has(capKey)
				) {
					thinkingExtras.max_thinking_tokens = this.options.openAiMaxThinkingTokens
				}

				const includeReasoning =
					reasoning && !reasoningUnsupported.has(capKey) && this.options.openAiThinking !== "disabled"

				const req: OpenAI.Chat.Completions.ChatCompletionCreateParamsStreaming & Record<string, unknown> = {
					model: modelId,
					...(modelInfo.supportsTemperature !== false &&
						(this.options.modelTemperature != null || deepseekReasoner) && {
							temperature: this.options.modelTemperature ?? DEEP_SEEK_DEFAULT_TEMPERATURE,
						}),
					messages: applyThoughtSignatures(messages, convertedMessages, { origin: signatureOrigin }),
					stream: true as const,
					...(isGrokXAI || usageUnsupported.has(capKey) ? {} : { stream_options: { include_usage: true } }),
					...(includeReasoning ? reasoning : {}),
					...thinkingExtras,
					tools: this.convertToolsForOpenAI(metadata?.tools, useStrictTools),
					tool_choice: metadata?.tool_choice,
					...(parallelToolCallsUnsupported.has(capKey)
						? {}
						: { parallel_tool_calls: metadata?.parallelToolCalls ?? true }),
				}

				this.addMaxTokensIfNeeded(req, modelInfo, capKey)
				return this.withExtraBody(req)
			}

			const streamOrCompletion = await this.createChatCompletionWithCompatibility<
				ReturnType<typeof buildStreamingRequest>,
				AsyncIterable<OpenAI.Chat.Completions.ChatCompletionChunk> | OpenAI.Chat.Completions.ChatCompletion
			>(
				buildStreamingRequest,
				{
					signal: metadata?.abortSignal,
					...(hasUsableTimeout(metadata?.timeoutMs) ? { timeout: toSdkTimeoutMs(metadata.timeoutMs) } : {}),
					...(isAzureAiInference ? { path: OPENAI_AZURE_AI_INFERENCE_PATH } : {}),
				},
				{ capKey, allowStrictFallback, abortSignal: metadata?.abortSignal },
			)

			// Some office OpenAI-compatible gateways ignore `stream: true` and return a JSON ChatCompletion.
			if (!isAsyncIterableStream<OpenAI.Chat.Completions.ChatCompletionChunk>(streamOrCompletion)) {
				const completion = streamOrCompletion
				const choice = completion?.choices?.[0]
				const message = choice?.message as
					| (OpenAI.Chat.Completions.ChatCompletionMessage & {
							reasoning_content?: string
							reasoning?: string
					  })
					| undefined
				const reasoningText = message?.reasoning_content || message?.reasoning
				if (reasoningText) {
					yield { type: "reasoning", text: reasoningText }
				}
				signatureReader.update(message?.tool_calls)
				if (message?.tool_calls) {
					for (const toolCall of message.tool_calls) {
						if (toolCall.type === "function") {
							yield {
								type: "tool_call",
								id: toolCall.id,
								name: toolCall.function.name,
								arguments: toolCall.function.arguments,
							}
						}
					}
				}
				if (message?.content) {
					yield { type: "text", text: message.content }
				}
				if (completion?.usage) {
					yield this.processUsageMetrics(completion.usage, modelInfo)
				}
				return
			}

			const matcher = new TagMatcher(
				["think", "thought"],
				(chunk) =>
					({
						type: chunk.matched ? "reasoning" : "text",
						text: chunk.data,
					}) as const,
			)

			let lastUsage
			const activeToolCallIds = new Set<string>()
			const idleTimeoutMs = hasUsableTimeout(metadata?.timeoutMs)
				? toSdkTimeoutMs(metadata.timeoutMs)
				: this.timeoutMs

			for await (const chunk of this.withIdleStreamWatchdog(
				streamOrCompletion,
				idleTimeoutMs,
				metadata?.abortSignal,
			)) {
				const delta = chunk.choices?.[0]?.delta ?? {}
				const finishReason = chunk.choices?.[0]?.finish_reason
				signatureReader.update(delta.tool_calls)

				const reasoningText = extractReasoningFromDelta(delta)
				if (reasoningText) {
					yield { type: "reasoning", text: reasoningText }
				}

				if (delta.content) {
					for (const chunk of matcher.update(delta.content)) {
						yield chunk
					}
				}

				yield* this.processToolCalls(delta, finishReason, activeToolCallIds)

				if (chunk.usage) {
					lastUsage = chunk.usage
				}
			}

			for (const chunk of matcher.final()) {
				yield chunk
			}

			if (lastUsage) {
				yield this.processUsageMetrics(lastUsage, modelInfo)
			}
		} else {
			const capKey = capabilityKey(this.options.openAiBaseUrl, modelId)
			const allowStrictFallback = this.options.openAiStrictToolSchemas === undefined

			const buildNonStreamingRequest = () => {
				const useStrictTools =
					this.options.openAiStrictToolSchemas !== undefined
						? this.options.openAiStrictToolSchemas
						: !strictToolsUnsupported.has(capKey) && DEFAULT_OPEN_AI_STRICT_TOOL_SCHEMAS

				const thinkingExtras: Record<string, unknown> = {}
				if (
					this.options.openAiThinking &&
					this.options.openAiThinking !== "auto" &&
					!thinkingUnsupported.has(capKey)
				) {
					thinkingExtras.chat_template_kwargs = {
						enable_thinking: this.options.openAiThinking === "enabled",
					}
				}
				if (
					(this.options.openAiMaxThinkingTokens ?? 0) > 0 &&
					this.options.openAiThinking !== "disabled" &&
					!reasoningUnsupported.has(capKey)
				) {
					thinkingExtras.max_thinking_tokens = this.options.openAiMaxThinkingTokens
				}

				const includeReasoning =
					reasoning && !reasoningUnsupported.has(capKey) && this.options.openAiThinking !== "disabled"

				const req: OpenAI.Chat.Completions.ChatCompletionCreateParamsNonStreaming & Record<string, unknown> = {
					model: modelId,
					messages: deepseekReasoner
						? convertToR1Format([{ role: "user", content: systemPrompt }, ...messages])
						: [systemMessage, ...convertToOpenAiMessages(messages)],
					...(includeReasoning ? reasoning : {}),
					...thinkingExtras,
					tools: this.convertToolsForOpenAI(metadata?.tools, useStrictTools),
					tool_choice: metadata?.tool_choice,
					...(parallelToolCallsUnsupported.has(capKey)
						? {}
						: { parallel_tool_calls: metadata?.parallelToolCalls ?? true }),
				}

				req.messages = applyThoughtSignatures(messages, req.messages, {
					origin: signatureOrigin,
				})
				this.addMaxTokensIfNeeded(req, modelInfo, capKey)
				return this.withExtraBody(req)
			}

			const response = await this.createChatCompletionWithCompatibility<
				ReturnType<typeof buildNonStreamingRequest>,
				OpenAI.Chat.Completions.ChatCompletion
			>(
				buildNonStreamingRequest,
				{
					signal: metadata?.abortSignal,
					...(hasUsableTimeout(metadata?.timeoutMs) ? { timeout: toSdkTimeoutMs(metadata.timeoutMs) } : {}),
					...(this._isAzureAiInference(modelUrl) ? { path: OPENAI_AZURE_AI_INFERENCE_PATH } : {}),
				},
				{ capKey, allowStrictFallback, abortSignal: metadata?.abortSignal },
			)

			const message = response.choices?.[0]?.message
			signatureReader.update(message?.tool_calls)

			if (message?.tool_calls) {
				for (const toolCall of message.tool_calls) {
					if (toolCall.type === "function") {
						yield {
							type: "tool_call",
							id: toolCall.id,
							name: toolCall.function.name,
							arguments: toolCall.function.arguments,
						}
					}
				}
			}

			yield {
				type: "text",
				text: message?.content || "",
			}

			yield this.processUsageMetrics(response.usage, modelInfo)
		}
	}

	/** Sends the opt-in Responses request through the shared input and stream transforms. */
	private async *handleResponsesApiMessage(
		systemPrompt: string,
		messages: Anthropic.Messages.MessageParam[],
		metadata?: ApiHandlerCreateMessageMetadata,
	): ApiStream {
		this.responsesReasoning = []
		const { info: modelInfo, reasoning } = this.getModel()
		// Stryker disable next-line LogicalOperator: equivalent. An unset option makes `&&`
		// yield undefined, which the parameter default in convertToolsForOpenAI turns back into
		// the same strict value as `??`.
		const strictToolSchemas = this.options.openAiStrictToolSchemas ?? DEFAULT_OPEN_AI_STRICT_TOOL_SCHEMAS

		const reasoningItems = new Map<string, OpenAI.Responses.ResponseReasoningItem>()
		const captureReasoning = (value: unknown) => {
			const item = readResponsesReasoningItem(value)
			if (item) reasoningItems.set(item.id, item)
		}
		const body = buildResponsesRequest({
			options: this.options,
			modelInfo,
			reasoning,
			systemPrompt,
			messages,
			metadata,
			tools: this.convertToolsForOpenAI(metadata?.tools, strictToolSchemas),
			extraBody: this.extraBody,
			reasoningScope: responsesReasoningScope(this.client.baseURL),
		})

		// Bridge the external abort signal only after every throw-prone part of
		// request construction has run, so a construction failure cannot leak a
		// listener on the caller's long-lived signal.
		const { signal: abortSignal, dispose: removeExternalAbortListener } = bridgeExternalAbortSignal(
			metadata?.abortSignal,
		)

		try {
			const requestOptions = abortSignal ? { signal: abortSignal } : undefined
			if (body.stream) {
				const stream = await this.client.responses.create({ ...body, stream: true }, requestOptions)
				let completed = false
				yield* processResponsesApiStream(stream, createUsageNormalizer(), {
					onOutputItem: captureReasoning,
					onCompleted: (output) => {
						completed = true
						if (output) {
							reasoningItems.clear()
							output.forEach(captureReasoning)
						}
					},
				})
				if (!completed) throw new Error("Responses API stream ended before a completed response")
			} else {
				const response = await this.client.responses.create({ ...body, stream: false }, requestOptions)
				assertResponsesApiSuccess(response)
				for (const item of response.output) {
					captureReasoning(item)
					if (item.type === "message") {
						for (const content of item.content) {
							if (content.type === "output_text") yield { type: "text", text: content.text }
						}
					} else if (item.type === "function_call") {
						yield { type: "tool_call", id: item.call_id, name: item.name, arguments: item.arguments }
					} else if (item.type === "reasoning") {
						for (const summary of item.summary ?? []) yield { type: "reasoning", text: summary.text }
					}
				}
				const usage = createUsageNormalizer()(response.usage)
				if (usage) yield usage
			}
			this.responsesReasoning = [...reasoningItems.values()]
		} catch (error) {
			if (error instanceof OutputTokenLimitError) throw error
			if (isRequestAborted(error, abortSignal)) throw createAbortError(this.providerName)
			throw handleOpenAIError(error, this.providerName)
		} finally {
			removeExternalAbortListener()
		}
	}

	getReasoningDetails(): ScopedResponsesReasoningItem[] | undefined {
		if (!this.options.openAiUseResponsesApi || !this.responsesReasoning.length) return undefined
		const endpoint = responsesReasoningScope(this.client.baseURL)
		return structuredClone(this.responsesReasoning).map((item) => ({
			...item,
			format: "openai-responses-v1" as const,
			provider: providerIdentifiers.openai,
			endpoint,
		}))
	}

	getThoughtSignature(): string | undefined {
		return this.thoughtSignatureReader?.signature
	}

	getThoughtSignatureOrigin(): string | undefined {
		return this.signatureOrigin
	}

	protected processUsageMetrics(usage: OpenAiUsage, _modelInfo?: ModelInfo): ApiStreamUsageChunk {
		const inputTokens = usage?.prompt_tokens || 0
		const reportedCacheReadTokens = usage?.cache_read_input_tokens ?? usage?.prompt_tokens_details?.cached_tokens
		const cacheReadTokens =
			typeof reportedCacheReadTokens === "number" &&
			Number.isFinite(reportedCacheReadTokens) &&
			Number.isInteger(reportedCacheReadTokens) &&
			reportedCacheReadTokens >= 0 &&
			// Proxy-specific counters may exclude cache reads from prompt_tokens.
			// Only OpenAI's nested cached_tokens must be a subset of prompt_tokens.
			(usage?.cache_read_input_tokens != null || reportedCacheReadTokens <= inputTokens)
				? reportedCacheReadTokens || undefined
				: undefined

		return {
			type: "usage",
			inputTokens,
			outputTokens: usage?.completion_tokens || 0,
			cacheWriteTokens: usage?.cache_creation_input_tokens || undefined,
			cacheReadTokens,
		}
	}

	// Single gate for everything that depends on the R1 request format: message
	// conversion in createMessage() and reasoning retention in getModel(). Both
	// must agree, otherwise reasoning is converted for the request but stripped
	// from the follow-up context (or vice versa).
	private usesR1Format(modelId: string): boolean {
		return modelId.includes("deepseek-reasoner") || (this.options.openAiR1FormatEnabled ?? false)
	}

	override getModel() {
		const id = this.options.openAiModelId ?? ""
		const info: ModelInfo = this.options.openAiCustomModelInfo ?? openAiModelInfoSaneDefaults
		const params = getModelParams({
			format: "openai",
			modelId: id,
			model: info,
			// OpenAI Compatible edits effort in custom model info. The shared top-level
			// setting may be left over from another provider and must not override it.
			settings: { ...this.options, reasoningEffort: info.reasoningEffort },
			defaultTemperature: 0,
		})
		// Local OpenAI-compatible reasoning models (llama.cpp, LM Studio, Ollama)
		// stream reasoning_content, but Zoo Code strips it from the follow-up context
		// unless info.preserveReasoning is set. Whenever createMessage() treats the
		// model as R1 (deepseek-reasoner id or the R1 format toggle), also treat it
		// as preserving reasoning so the chain is fed back.
		return {
			id,
			info: this.usesR1Format(id) ? { ...info, preserveReasoning: true } : info,
			...params,
		}
	}

	async completePrompt(prompt: string, options?: CompletePromptOptions): Promise<string> {
		try {
			if (this.options.openAiUseResponsesApi) {
				const model = this.getModel()
				const body = buildResponsesRequest({
					options: { ...this.options, openAiStreamingEnabled: false },
					modelInfo: model.info,
					reasoning: model.reasoning,
					systemPrompt: "",
					messages: [{ role: "user", content: prompt }],
					tools: undefined,
					extraBody: this.extraBody,
					reasoningScope: responsesReasoningScope(this.client.baseURL),
				})
				const response = await this.client.responses.create(
					{ ...body, stream: false },
					{
						...(options?.abortSignal ? { signal: options.abortSignal } : {}),
						...(hasUsableTimeout(options?.timeoutMs) ? { timeout: toSdkTimeoutMs(options.timeoutMs) } : {}),
					},
				)
				assertResponsesApiSuccess(response)
				return response.output
					.flatMap((item) =>
						item.type === "message"
							? item.content
									.filter((content) => content.type === "output_text")
									.map((content) => content.text)
							: [],
					)
					.join("")
			}
			const isAzureAiInference = this._isAzureAiInference(this.options.openAiBaseUrl)
			const model = this.getModel()
			const modelInfo = model.info

			let requestOptions: OpenAI.Chat.Completions.ChatCompletionCreateParamsNonStreaming = {
				model: model.id,
				messages: [{ role: "user", content: prompt }],
				...model.reasoning,
			}

			// Add max_tokens if needed
			this.addMaxTokensIfNeeded(requestOptions, modelInfo)
			requestOptions = this.withExtraBody(requestOptions)

			let response
			try {
				response = await this.client.chat.completions.create(
					requestOptions,
					isAzureAiInference ? { path: OPENAI_AZURE_AI_INFERENCE_PATH } : {},
				)
			} catch (error) {
				throw handleOpenAIError(error, this.providerName)
			}

			return response.choices?.[0]?.message.content || ""
		} catch (error) {
			if (error instanceof OutputTokenLimitError) throw error
			if (isRequestAborted(error, options?.abortSignal)) throw createAbortError(this.providerName)
			if (error instanceof Error) {
				const wrapped = new Error(`${this.providerName} completion error: ${error.message}`, { cause: error })
				const source = error as Error & { status?: number; errorDetails?: unknown; code?: unknown }
				const target = wrapped as Error & { status?: number; errorDetails?: unknown; code?: unknown }
				if (source.status !== undefined) target.status = source.status
				if (source.errorDetails !== undefined) target.errorDetails = source.errorDetails
				if (source.code !== undefined) target.code = source.code
				throw wrapped
			}

			throw error
		}
	}

	private async *handleO3FamilyMessage(
		modelId: string,
		systemPrompt: string,
		messages: Anthropic.Messages.MessageParam[],
		metadata?: ApiHandlerCreateMessageMetadata,
	): ApiStream {
		const { info: modelInfo, reasoning } = this.getModel()
		const methodIsAzureAiInference = this._isAzureAiInference(this.options.openAiBaseUrl)
		// Stryker disable next-line LogicalOperator: equivalent. An unset option makes `&&`
		// yield undefined, which the parameter default in convertToolsForOpenAI turns back into
		// the same strict value as `??`.
		const strictToolSchemas = this.options.openAiStrictToolSchemas ?? DEFAULT_OPEN_AI_STRICT_TOOL_SCHEMAS

		if (this.options.openAiStreamingEnabled ?? true) {
			const isGrokXAI = this._isGrokXAI(this.options.openAiBaseUrl)

			let requestOptions: OpenAI.Chat.Completions.ChatCompletionCreateParamsStreaming = {
				model: modelId,
				messages: [
					{
						role: "developer",
						content: sanitizeSurrogates(`Formatting re-enabled\n${systemPrompt}`),
					},
					...convertToOpenAiMessages(messages),
				],
				stream: true,
				...(isGrokXAI ? {} : { stream_options: { include_usage: true } }),
				...reasoning,
				temperature: undefined,
				// Tools are always present (minimum ALWAYS_AVAILABLE_TOOLS)
				tools: this.convertToolsForOpenAI(metadata?.tools, strictToolSchemas),
				tool_choice: metadata?.tool_choice,
				parallel_tool_calls: metadata?.parallelToolCalls ?? true,
			}

			// O3 family models do not support the deprecated max_tokens parameter
			// but they do support max_completion_tokens (the modern OpenAI parameter)
			// This allows O3 models to limit response length when includeMaxTokens is enabled
			this.addMaxTokensIfNeeded(requestOptions, modelInfo)
			requestOptions = this.withExtraBody(requestOptions)

			let stream
			try {
				stream = await this.client.chat.completions.create(requestOptions, {
					signal: metadata?.abortSignal,
					...(hasUsableTimeout(metadata?.timeoutMs) ? { timeout: toSdkTimeoutMs(metadata.timeoutMs) } : {}),
					...(methodIsAzureAiInference ? { path: OPENAI_AZURE_AI_INFERENCE_PATH } : {}),
				})
			} catch (error) {
				throw handleOpenAIError(error, this.providerName)
			}

			yield* this.handleStreamResponse(stream)
		} else {
			let requestOptions: OpenAI.Chat.Completions.ChatCompletionCreateParamsNonStreaming = {
				model: modelId,
				messages: [
					{
						role: "developer",
						content: sanitizeSurrogates(`Formatting re-enabled\n${systemPrompt}`),
					},
					...convertToOpenAiMessages(messages),
				],
				...reasoning,
				temperature: undefined,
				// Tools are always present (minimum ALWAYS_AVAILABLE_TOOLS)
				tools: this.convertToolsForOpenAI(metadata?.tools, strictToolSchemas),
				tool_choice: metadata?.tool_choice,
				parallel_tool_calls: metadata?.parallelToolCalls ?? true,
			}

			// O3 family models do not support the deprecated max_tokens parameter
			// but they do support max_completion_tokens (the modern OpenAI parameter)
			// This allows O3 models to limit response length when includeMaxTokens is enabled
			this.addMaxTokensIfNeeded(requestOptions, modelInfo)
			requestOptions = this.withExtraBody(requestOptions)

			let response
			try {
				response = await this.client.chat.completions.create(requestOptions, {
					signal: metadata?.abortSignal,
					...(hasUsableTimeout(metadata?.timeoutMs) ? { timeout: toSdkTimeoutMs(metadata.timeoutMs) } : {}),
					...(methodIsAzureAiInference ? { path: OPENAI_AZURE_AI_INFERENCE_PATH } : {}),
				})
			} catch (error) {
				throw handleOpenAIError(error, this.providerName)
			}

			const message = response.choices?.[0]?.message
			if (message?.tool_calls) {
				for (const toolCall of message.tool_calls) {
					if (toolCall.type === "function") {
						yield {
							type: "tool_call",
							id: toolCall.id,
							name: toolCall.function.name,
							arguments: toolCall.function.arguments,
						}
					}
				}
			}

			yield {
				type: "text",
				text: message?.content || "",
			}
			yield this.processUsageMetrics(response.usage)
		}
	}

	private async *handleStreamResponse(stream: AsyncIterable<OpenAI.Chat.Completions.ChatCompletionChunk>): ApiStream {
		const activeToolCallIds = new Set<string>()

		for await (const chunk of stream) {
			const delta = chunk.choices?.[0]?.delta
			const finishReason = chunk.choices?.[0]?.finish_reason

			if (delta) {
				if (delta.content) {
					yield {
						type: "text",
						text: delta.content,
					}
				}

				yield* this.processToolCalls(delta, finishReason, activeToolCallIds)
			}

			if (chunk.usage) {
				yield this.processUsageMetrics(chunk.usage)
			}
		}
	}

	/**
	 * Helper generator to process tool calls from a stream chunk.
	 * Tracks active tool call IDs and yields tool_call_partial and tool_call_end events.
	 * @param delta - The delta object from the stream chunk
	 * @param finishReason - The finish_reason from the stream chunk
	 * @param activeToolCallIds - Set to track active tool call IDs (mutated in place)
	 */
	protected *processToolCalls(
		delta: OpenAI.Chat.Completions.ChatCompletionChunk.Choice.Delta | undefined,
		finishReason: string | null | undefined,
		activeToolCallIds: Set<string>,
	): Generator<
		| { type: "tool_call_partial"; index: number; id?: string; name?: string; arguments?: string }
		| { type: "tool_call_end"; id: string }
	> {
		if (delta?.tool_calls) {
			for (const toolCall of delta.tool_calls) {
				if (toolCall.id) {
					activeToolCallIds.add(toolCall.id)
				}
				yield {
					type: "tool_call_partial",
					index: toolCall.index,
					id: toolCall.id,
					name: toolCall.function?.name,
					arguments: toolCall.function?.arguments,
				}
			}
		}

		// Emit tool_call_end events when finish_reason is "tool_calls"
		// This ensures tool calls are finalized even if the stream doesn't properly close
		if (finishReason === "tool_calls" && activeToolCallIds.size > 0) {
			for (const id of activeToolCallIds) {
				yield { type: "tool_call_end", id }
			}
			activeToolCallIds.clear()
		}
	}

	private async createChatCompletionWithCompatibility<TReq extends Record<string, unknown>, TRes>(
		buildRequest: () => TReq,
		requestOptions: Record<string, unknown>,
		context: {
			capKey: string
			allowStrictFallback: boolean
			abortSignal?: AbortSignal
		},
	): Promise<TRes> {
		const { capKey, allowStrictFallback, abortSignal } = context
		const limiter = limiterFor(
			this.options.openAiBaseUrl || "https://api.openai.com/v1",
			this.options.openAiMaxRequestsPerMinute ?? 0,
		)

		for (let rateAttempt = 0; ; rateAttempt++) {
			await limiter.acquire(abortSignal)
			const body = buildRequest()

			try {
				return (await this.client.chat.completions.create(
					body as unknown as OpenAI.Chat.Completions.ChatCompletionCreateParamsStreaming,
					requestOptions,
				)) as unknown as TRes
			} catch (error) {
				const { status, body: errBody } = extractErrorStatusAndBody(error)

				// Rate limit (429 / 503): retry internally only when the server provides an explicit
				// Retry-After or nextAccessTime reset window, or when client-side RPM pacing is enabled;
				// otherwise propagate immediately so Task.backoffAndAnnounce handles standard retries.
				if (status === 429 || status === 503) {
					const retryAfter = readHeaderValue((error as { headers?: unknown })?.headers, "retry-after")
					const statedReset = parseNextAccessTime(errBody)
					const hasServerWaitHint = retryAfter !== undefined || statedReset !== undefined
					const hasRpmPacing = (this.options.openAiMaxRequestsPerMinute ?? 0) > 0
					if (hasServerWaitHint || hasRpmPacing) {
						const waitMs = retryDelayMs(status, retryAfter, errBody, rateAttempt)
						if (rateAttempt < MAX_RATE_LIMIT_RETRIES && waitMs <= MAX_RETRY_WAIT_MS) {
							await sleepWithSignal(waitMs, abortSignal)
							continue
						}
					}
					if (statedReset !== undefined && statedReset > 0) {
						const wrapped = handleOpenAIError(error, this.providerName)
						wrapped.message = `${wrapped.message} (Access resumes around ${new Date(Date.now() + statedReset).toISOString()})`
						throw wrapped
					}
					throw handleOpenAIError(error, this.providerName)
				}

				// Independent session-memoized capability fallbacks (ported from qwen-agent).
				let updatedCapability = false
				if ("stream_options" in body && isUsageRejection(status, errBody) && !usageUnsupported.has(capKey)) {
					usageUnsupported.add(capKey)
					updatedCapability = true
				}
				if (
					"chat_template_kwargs" in body &&
					isThinkingRejection(status, errBody) &&
					!thinkingUnsupported.has(capKey)
				) {
					thinkingUnsupported.add(capKey)
					updatedCapability = true
				}
				if (
					("reasoning_effort" in body || "max_thinking_tokens" in body) &&
					isReasoningRejection(status, errBody) &&
					!reasoningUnsupported.has(capKey)
				) {
					reasoningUnsupported.add(capKey)
					updatedCapability = true
				}
				if (
					"max_completion_tokens" in body &&
					isMaxCompletionTokensRejection(status, errBody) &&
					!maxCompletionTokensUnsupported.has(capKey)
				) {
					maxCompletionTokensUnsupported.add(capKey)
					updatedCapability = true
				}
				if (
					"parallel_tool_calls" in body &&
					isParallelToolCallsRejection(status, errBody) &&
					!parallelToolCallsUnsupported.has(capKey)
				) {
					parallelToolCallsUnsupported.add(capKey)
					updatedCapability = true
				}
				if (
					allowStrictFallback &&
					Array.isArray(body.tools) &&
					body.tools.length > 0 &&
					isStrictToolRejection(status, errBody) &&
					!strictToolsUnsupported.has(capKey)
				) {
					strictToolsUnsupported.add(capKey)
					updatedCapability = true
				}

				if (updatedCapability) {
					continue
				}

				throw handleOpenAIError(error, this.providerName)
			}
		}
	}

	private async *withIdleStreamWatchdog<T>(
		stream: AsyncIterable<T>,
		idleTimeoutMs: number,
		abortSignal?: AbortSignal,
	): AsyncGenerator<T> {
		const iterator = stream[Symbol.asyncIterator]()
		const effectiveTimeout = Math.max(5_000, idleTimeoutMs)

		try {
			for (;;) {
				let timer: ReturnType<typeof setTimeout> | undefined
				const nextPromise = iterator.next()
				const timeoutPromise = new Promise<never>((_, reject) => {
					timer = setTimeout(() => {
						reject(
							new Error(
								`No response from the model for ${Math.round(effectiveTimeout / 1000)}s. Raise "zoo-code.apiRequestTimeout" or check that the server is healthy.`,
							),
						)
					}, effectiveTimeout)
				})
				let abortListener: (() => void) | undefined
				const abortPromise = abortSignal
					? new Promise<never>((_, reject) => {
							if (abortSignal.aborted) {
								reject(createAbortError(this.providerName))
								return
							}
							abortListener = () => reject(createAbortError(this.providerName))
							abortSignal.addEventListener("abort", abortListener, { once: true })
						})
					: undefined

				try {
					const racers: Array<Promise<IteratorResult<T>>> = [nextPromise, timeoutPromise]
					if (abortPromise) {
						racers.push(abortPromise)
					}
					const step = await Promise.race(racers)
					if (step.done) {
						return
					}
					yield step.value
				} finally {
					if (timer !== undefined) {
						clearTimeout(timer)
					}
					if (abortSignal && abortListener) {
						abortSignal.removeEventListener("abort", abortListener)
					}
				}
			}
		} finally {
			if (typeof iterator.return === "function") {
				await iterator.return().catch(() => undefined)
			}
		}
	}

	protected _getUrlHost(baseUrl?: string): string {
		try {
			return new URL(baseUrl ?? "").hostname
		} catch {
			return ""
		}
	}

	private _isGrokXAI(baseUrl?: string): boolean {
		const urlHost = this._getUrlHost(baseUrl)
		return urlHost === "api.x.ai" || urlHost.endsWith(".x.ai")
	}

	protected _isAzureAiInference(baseUrl?: string): boolean {
		return isAzureAiInferenceBaseUrl(baseUrl) && !isAzureV1BaseUrl(baseUrl)
	}

	/**
	 * Adds max_completion_tokens (or max_tokens when the endpoint rejects max_completion_tokens)
	 * to the request body if needed based on provider configuration.
	 */
	protected addMaxTokensIfNeeded(
		requestOptions:
			| (OpenAI.Chat.Completions.ChatCompletionCreateParamsStreaming & { max_tokens?: number | null })
			| (OpenAI.Chat.Completions.ChatCompletionCreateParamsNonStreaming & { max_tokens?: number | null }),
		modelInfo: ModelInfo,
		capKey?: string,
	): void {
		const maxTokens = resolveOpenAiCompatibleMaxTokens(this.options, modelInfo)
		if (maxTokens !== undefined) {
			if (capKey && maxCompletionTokensUnsupported.has(capKey)) {
				requestOptions.max_tokens = maxTokens
			} else {
				requestOptions.max_completion_tokens = maxTokens
			}
		}
	}

	private withExtraBody<T extends object>(requestOptions: T): T {
		return { ...this.extraBody, ...requestOptions }
	}
}

function readModelContextWindow(entry: unknown): number | undefined {
	if (!entry || typeof entry !== "object") {
		return undefined
	}
	const item = entry as Record<string, unknown> & { meta?: Record<string, unknown> }
	const candidates = [
		item.max_model_len,
		item.context_length,
		item.max_context_length,
		item.context_window,
		item.n_ctx,
		item.meta?.n_ctx_train,
		item.meta?.n_ctx,
	]
	for (const value of candidates) {
		const n = Number(value)
		if (Number.isFinite(n) && n > 0) {
			return Math.floor(n)
		}
	}
	return undefined
}

export async function getOpenAiModels(baseUrl?: string, apiKey?: string, openAiHeaders?: Record<string, string>) {
	try {
		if (!baseUrl) {
			return []
		}

		// Trim whitespace and normalize trailing slashes / `/chat/completions`.
		const normalizedBaseUrl = normalizeOpenAiCompatibleBaseUrl(baseUrl)

		if (!normalizedBaseUrl || !URL.canParse(normalizedBaseUrl)) {
			return []
		}

		const modelsUrl = `${normalizedBaseUrl}/models`
		const config: Record<string, unknown> = {}
		const headers: Record<string, string> = {
			...(openAiHeaders || {}),
		}

		const trimmedKey = apiKey?.trim()
		if (trimmedKey && trimmedKey !== NOT_PROVIDED) {
			headers["Authorization"] = `Bearer ${trimmedKey}`
		}

		if (Object.keys(headers).length > 0) {
			config["headers"] = headers
		}

		const proxyUrl = getSystemProxyUrl(modelsUrl)
		if (proxyUrl) {
			if (modelsUrl.startsWith("https:")) {
				const { HttpsProxyAgent } = await import("https-proxy-agent")
				config["httpsAgent"] = new HttpsProxyAgent(proxyUrl)
			} else {
				const { HttpProxyAgent } = await import("http-proxy-agent")
				config["httpAgent"] = new HttpProxyAgent(proxyUrl)
			}
			config["proxy"] = false
		}

		const response = await axios.get(modelsUrl, config)
		const entries = Array.isArray(response.data?.data)
			? response.data.data
			: Array.isArray(response.data)
				? response.data
				: []
		const modelsArray = entries
			.map((model: { id?: unknown }) => (typeof model?.id === "string" ? model.id : undefined))
			.filter((id: string | undefined): id is string => Boolean(id))
		return [...new Set<string>(modelsArray)]
	} catch {
		return []
	}
}

/**
 * Minimal non-streaming probe (ported from qwen-agent's testConnection) used by
 * the OpenAI Compatible settings "Test Connection" button.
 */
export async function testOpenAiConnection(
	options: ApiHandlerOptions & { abortSignal?: AbortSignal },
): Promise<OpenAiConnectionProbeResult> {
	const rawBaseUrl = (options.openAiBaseUrl || "").trim()
	const normalizedBaseUrl = normalizeOpenAiCompatibleBaseUrl(rawBaseUrl)
	if (!normalizedBaseUrl || !URL.canParse(normalizedBaseUrl)) {
		return {
			ok: false,
			error: "Base URL is empty or invalid.",
		}
	}

	const modelId = (options.openAiModelId || "").trim()
	if (!modelId) {
		return {
			ok: false,
			error: "Model ID is empty.",
		}
	}

	const controller = new AbortController()
	const timer = setTimeout(() => controller.abort(), 30_000)
	const externalSignal = options.abortSignal
	const onExternalAbort = () => controller.abort()
	externalSignal?.addEventListener("abort", onExternalAbort, { once: true })

	const customFetch = createOpenAiCompatibleFetch({ explicitHeaders: options.openAiHeaders })
	const headers: Record<string, string> = {
		"Content-Type": "application/json",
		Accept: "application/json",
		...(options.openAiHeaders || {}),
	}
	const trimmedKey = options.openAiApiKey?.trim()
	if (trimmedKey && trimmedKey !== NOT_PROVIDED) {
		headers["Authorization"] = `Bearer ${trimmedKey}`
	}

	const chatUrl = `${normalizedBaseUrl}/chat/completions`
	const modelsUrl = `${normalizedBaseUrl}/models`
	const capKey = capabilityKey(normalizedBaseUrl, modelId)
	const limiter = limiterFor(normalizedBaseUrl, options.openAiMaxRequestsPerMinute ?? 0)

	const fetchPaced = async (url: string, init: RequestInit): Promise<Response> => {
		for (let attempt = 0; ; attempt++) {
			await limiter.acquire(controller.signal)
			const res = await customFetch(url, init)
			if (res.status !== 429 && res.status !== 503) {
				return res
			}
			const text = await res.text().catch(() => "")
			const waitMs = retryDelayMs(res.status, res.headers.get("retry-after"), text, attempt)
			if (attempt >= MAX_RATE_LIMIT_RETRIES || waitMs > MAX_RETRY_WAIT_MS) {
				return new Response(text, { status: res.status, statusText: res.statusText })
			}
			await sleepWithSignal(waitMs, controller.signal)
		}
	}

	try {
		const body: Record<string, unknown> = {
			model: modelId,
			messages: [{ role: "user", content: "Reply with the single word: ready" }],
			max_tokens: 256,
			temperature: 0,
			stream: false,
			...(thinkingUnsupported.has(capKey) ? {} : { chat_template_kwargs: { enable_thinking: false } }),
		}

		let res = await fetchPaced(chatUrl, {
			method: "POST",
			headers,
			body: JSON.stringify(body),
			signal: controller.signal,
		})

		if (!res.ok) {
			const errText = await res.text().catch(() => "")
			let retried = false
			if (isThinkingRejection(res.status, errText)) {
				thinkingUnsupported.add(capKey)
				delete body.chat_template_kwargs
				retried = true
			}
			if (/max_tokens/i.test(errText) && /max_completion_tokens/i.test(errText)) {
				delete body.max_tokens
				body.max_completion_tokens = 256
				retried = true
			}
			if (retried) {
				res = await fetchPaced(chatUrl, {
					method: "POST",
					headers,
					body: JSON.stringify(body),
					signal: controller.signal,
				})
			} else {
				return {
					ok: false,
					error: `HTTP ${res.status}: ${errText.slice(0, 400)}`,
				}
			}
			if (!res.ok) {
				const retryErrText = await res.text().catch(() => "")
				return {
					ok: false,
					error: `HTTP ${res.status}: ${retryErrText.slice(0, 400)}`,
				}
			}
		}

		const json = (await res.json()) as {
			choices?: Array<{
				message?: { content?: unknown; reasoning_content?: unknown; reasoning?: unknown }
			}>
		}
		const message = json?.choices?.[0]?.message ?? {}
		const reply = typeof message.content === "string" ? message.content.trim() : ""
		const reasoning =
			typeof message.reasoning_content === "string"
				? message.reasoning_content
				: typeof message.reasoning === "string"
					? message.reasoning
					: ""

		let note: string | undefined
		if (!reply && reasoning) {
			note = "Model returned only reasoning within 256 tokens; chat probe succeeded."
		} else if (!reply) {
			note = "Endpoint responded with HTTP 200 and an empty message content."
		}

		// Probe /models metadata without failing the connection test if unavailable.
		let modelsAvailable = false
		let modelsNote: string | undefined
		let probedModel: string | undefined
		let contextWindow: number | undefined

		try {
			const modelsRes = await fetchPaced(modelsUrl, {
				method: "GET",
				headers: { ...headers, Accept: "application/json" },
				signal: controller.signal,
			})
			if (!modelsRes.ok) {
				modelsNote = `/models returned HTTP ${modelsRes.status}`
			} else {
				const modelsJson = (await modelsRes.json()) as { data?: unknown } | unknown[]
				const entries = Array.isArray((modelsJson as { data?: unknown })?.data)
					? ((modelsJson as { data: unknown[] }).data ?? [])
					: Array.isArray(modelsJson)
						? modelsJson
						: []
				if (!entries.length) {
					modelsNote = "/models returned no models"
				} else {
					const matched =
						entries.find(
							(item) => item && typeof item === "object" && (item as { id?: unknown }).id === modelId,
						) ?? entries[0]
					modelsAvailable = true
					probedModel =
						matched && typeof matched === "object" && typeof (matched as { id?: unknown }).id === "string"
							? (matched as { id: string }).id
							: undefined
					contextWindow = readModelContextWindow(matched)
					if (contextWindow) {
						observedContextWindows.set(capKey, contextWindow)
					}
				}
			}
		} catch (err) {
			modelsNote = `/models unavailable (${err instanceof Error ? err.message : String(err)})`
		}

		const configuredWindow = options.openAiCustomModelInfo?.contextWindow
		const contextWarning =
			contextWindow && configuredWindow && configuredWindow > contextWindow
				? `Configured context window (${configuredWindow.toLocaleString()}) exceeds server's reported ${contextWindow.toLocaleString()}-token limit.`
				: undefined

		return {
			ok: true,
			reply,
			note,
			model: probedModel,
			contextWindow,
			contextWarning,
			modelsAvailable,
			modelsNote,
		}
	} catch (error) {
		return {
			ok: false,
			error: error instanceof Error ? error.message : String(error),
		}
	} finally {
		clearTimeout(timer)
		externalSignal?.removeEventListener("abort", onExternalAbort)
	}
}
