import { describe, it, expect, vi } from "vitest"
import { TelemetryEventName, type TelemetryClient } from "@roo-code/types"

import { TelemetryService } from "../TelemetryService"
import { PostHogTelemetryClient } from "../PostHogTelemetryClient"
import { hashDistinctId } from "../distinct-id"

describe("TelemetryService (Privacy Build)", () => {
	it("PostHogTelemetryClient is a no-op and never enables telemetry", async () => {
		const client = new PostHogTelemetryClient()
		expect(client.isTelemetryEnabled()).toBe(false)

		client.updateTelemetryState(true)
		expect(client.isTelemetryEnabled()).toBe(false)

		await expect(client.capture({ event: TelemetryEventName.TASK_CREATED })).resolves.toBeUndefined()
		await expect(client.captureException(new Error("boom"))).resolves.toBeUndefined()
		await expect(client.shutdown()).resolves.toBeUndefined()
	})

	it("TelemetryService never dispatches events or exceptions to registered clients", async () => {
		const mockClient: TelemetryClient = {
			capture: vi.fn().mockResolvedValue(undefined),
			captureException: vi.fn().mockResolvedValue(undefined),
			setProvider: vi.fn(),
			updateTelemetryState: vi.fn(),
			isTelemetryEnabled: vi.fn().mockReturnValue(true),
			shutdown: vi.fn().mockResolvedValue(undefined),
		}

		const service = new TelemetryService([mockClient])
		service.updateTelemetryState(true)
		expect(mockClient.updateTelemetryState).toHaveBeenCalledWith(false)
		expect(service.isTelemetryEnabled()).toBe(false)

		service.captureTaskCreated("task-1")
		service.captureTaskCompleted("task-1")
		service.captureException(new Error("boom"))

		expect(mockClient.capture).not.toHaveBeenCalled()
		expect(mockClient.captureException).not.toHaveBeenCalled()

		await service.shutdown()
		expect(mockClient.shutdown).toHaveBeenCalledTimes(1)
	})

	it("hashDistinctId deterministically hashes identifiers", () => {
		expect(hashDistinctId("machine-1")).toBe(hashDistinctId("machine-1"))
		expect(hashDistinctId("machine-1")).not.toBe("machine-1")
	})
})
