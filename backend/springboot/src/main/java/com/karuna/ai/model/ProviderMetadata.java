package com.karuna.ai.model;

import java.util.Map;

public record ProviderMetadata(
		String providerName,
		String model,
		String finishReason,
		long latencyMs) {
}
