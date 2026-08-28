package com.karuna.ai.model;

import java.math.BigDecimal;
import java.util.Map;

public record UsageMetadata(
		int promptTokens,
		int completionTokens,
		int totalTokens,
		BigDecimal cost) {

	public static UsageMetadata zero() {
		return new UsageMetadata(0, 0, 0, BigDecimal.ZERO);
	}
}
