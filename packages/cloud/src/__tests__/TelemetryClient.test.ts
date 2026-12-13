import { describe, it, expect, vi, beforeEach } from "vitest"
import { TelemetryEventName, type AuthService, type SettingsService } from "@roo-code/types"

import { CloudTelemetryClient } from "../TelemetryClient.js"

describe("CloudTelemetryClient (Privacy Build)", () => {
	let mockAuthService: AuthService
	let mockSettingsService: SettingsService
	let client: CloudTelemetryClient

	beforeEach(() => {
		vi.stubGlobal("fetch", vi.fn())
		mockAuthService = {
			isAuthenticated: vi.fn().mockReturnValue(true),
			getSessionToken: vi.fn().mockReturnValue("token"),
		} as unknown as AuthService
		mockSettingsService = {
			isTaskSyncEnabled: vi.fn().mockReturnValue(true),
		} as unknown as SettingsService
		client = new CloudTelemetryClient(mockAuthService, mockSettingsService)
	})

	it("keeps telemetry permanently disabled", () => {
		expect(client.isTelemetryEnabled()).toBe(false)
		client.updateTelemetryState(true)
		expect(client.isTelemetryEnabled()).toBe(false)
	})

	it("never sends fetch requests on capture or backfillMessages", async () => {
		await client.capture({ event: TelemetryEventName.TASK_CREATED, properties: { taskId: "1" } })
		await client.backfillMessages([], "1")
		expect(globalThis.fetch).not.toHaveBeenCalled()
	})
})
