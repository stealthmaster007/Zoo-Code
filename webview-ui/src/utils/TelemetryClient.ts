import { type TelemetrySetting } from "@roo-code/types"

/**
 * Privacy-build no-op TelemetryClient.
 * Never loads posthog-js or sends telemetry from the webview.
 */
class TelemetryClient {
	private static instance: TelemetryClient
	private static telemetryEnabled: boolean = false

	public updateTelemetryState(
		_telemetrySetting: TelemetrySetting,
		_apiKey?: string,
		_distinctId?: string,
		_vscodeTelemetryEnabled: boolean = false,
	) {
		TelemetryClient.telemetryEnabled = false
	}

	public static getInstance(): TelemetryClient {
		if (!TelemetryClient.instance) {
			TelemetryClient.instance = new TelemetryClient()
		}

		return TelemetryClient.instance
	}

	public capture(_eventName: string, _properties?: Record<string, any>) {
		// Telemetry disabled in privacy build.
	}
}

export const telemetryClient = TelemetryClient.getInstance()
