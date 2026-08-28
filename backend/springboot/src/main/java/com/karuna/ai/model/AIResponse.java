package com.karuna.ai.model;

import java.util.List;
import java.util.Map;

public record AIResponse<T>(
		T content,
		UsageMetadata usage,
		ProviderMetadata metadata) {

	public static <T> AIResponse<T> of(T content, UsageMetadata usage, ProviderMetadata metadata) {
		return new AIResponse<>(content, usage, metadata);
	}
}
