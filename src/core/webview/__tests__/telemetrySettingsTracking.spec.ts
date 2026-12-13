import { describe, it, expect, vi, beforeEach } from "vitest"
import { TelemetryService } from "@roo-code/telemetry"
import { type TelemetrySetting, isTelemetryOptedIn } from "@roo-code/types"

describe("Telemetry Settings Tracking (Privacy Build)", () => {
	let mockTelemetryService: {
		captureTelemetrySettingsChanged: ReturnType<typeof vi.fn>
		updateTelemetryState: ReturnType<typeof vi.fn>
		hasInstance: ReturnType<typeof vi.fn>
	}

	beforeEach(() => {
		vi.clearAllMocks()

		mockTelemetryService = {
			captureTelemetrySettingsChanged: vi.fn(),
			updateTelemetryState: vi.fn(),
			hasInstance: vi.fn().mockReturnValue(true),
		}

		vi.spyOn(TelemetryService, "hasInstance").mockReturnValue(true)
		vi.spyOn(TelemetryService, "instance", "get").mockReturnValue(mockTelemetryService as any)
	})

	it.each(["unset", "enabled", "disabled"] as TelemetrySetting[])(
		"always treats %s as opted out in the privacy build",
		(setting) => {
			expect(isTelemetryOptedIn(setting)).toBe(false)
		},
	)

	it("keeps TelemetryService permanently disabled even if updateTelemetryState(true) is called", () => {
		const service = new (TelemetryService as any)([])
		service.updateTelemetryState(true)
		expect(service.isTelemetryEnabled()).toBe(false)
	})
})
