package com.karuna.ai.model;

import java.math.BigDecimal;
import java.util.Map;

public interface AIProvider {

	String providerName();

	AIResponse<String> chat(AIRequest request);

	<T> AIResponse<T> structuredChat(AIRequest request, Class<T> responseType);

	default AIResponse<Map<String, Object>> embeddings(AIRequest request) {
		throw new UnsupportedOperationException("Embeddings are not supported by " + providerName());
	}

	ProviderHealth health();
}
