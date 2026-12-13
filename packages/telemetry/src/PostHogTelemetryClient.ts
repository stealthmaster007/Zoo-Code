import { type TelemetryEvent, TelemetryEventName } from "@roo-code/types"

import { BaseTelemetryClient } from "./BaseTelemetryClient"

/**
 * Privacy-build no-op replacement for PostHogTelemetryClient.
 * Never imports posthog-node, never reads machine IDs, and never sends network traffic.
 */
export class PostHogTelemetryClient extends BaseTelemetryClient {
	constructor(debug = false) {
		super(
			{
				type: "exclude",
				events: [TelemetryEventName.TASK_MESSAGE, TelemetryEventName.LLM_COMPLETION],
			},
			debug,
		)
		this.telemetryEnabled = false
	}

	protected override isPropertyCapturable(_propertyName: string): boolean {
		return false
	}

	public override async capture(_event: TelemetryEvent): Promise<void> {
		// Telemetry disabled in privacy build.
	}

	public override async captureException(
		_error: Error,
		_additionalProperties?: Record<string, unknown>,
	): Promise<void> {
		// Telemetry disabled in privacy build.
	}

	public override updateTelemetryState(_didUserOptIn: boolean): void {
		this.telemetryEnabled = false
	}

	public override async shutdown(): Promise<void> {
		// No-op.
	}
}
