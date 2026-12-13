// pnpm --filter @roo-code/types test src/__tests__/telemetry.isTelemetryOptedIn.test.ts

import { isTelemetryOptedIn } from "../telemetry.js"

describe("isTelemetryOptedIn", () => {
	it.each(["enabled", "disabled", "unset", undefined] as const)(
		"returns false for %s in the privacy build",
		(setting) => {
			expect(isTelemetryOptedIn(setting)).toBe(false)
		},
	)
})
