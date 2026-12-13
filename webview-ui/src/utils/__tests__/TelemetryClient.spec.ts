import { telemetryClient } from "../TelemetryClient"

describe("TelemetryClient (Privacy Build)", () => {
	it("should be a singleton", () => {
		expect(telemetryClient).toBeDefined()
	})

	it("should expose no-op updateTelemetryState and capture methods", () => {
		expect(typeof telemetryClient.updateTelemetryState).toBe("function")
		expect(typeof telemetryClient.capture).toBe("function")

		expect(() => telemetryClient.updateTelemetryState("enabled", "key", "distinct", true)).not.toThrow()
		expect(() => telemetryClient.updateTelemetryState("disabled")).not.toThrow()
		expect(() => telemetryClient.updateTelemetryState("unset")).not.toThrow()

		expect(() => telemetryClient.capture("test_event")).not.toThrow()
		expect(() => telemetryClient.capture("test_event", { key: "value" })).not.toThrow()
	})
})
