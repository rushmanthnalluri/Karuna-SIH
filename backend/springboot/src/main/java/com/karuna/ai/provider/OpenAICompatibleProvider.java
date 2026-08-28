package com.karuna.ai.provider;

import java.util.Map;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import com.karuna.ai.exception.ProviderUnavailableException;
import com.karuna.ai.model.AIProvider;
import com.karuna.ai.model.AIRequest;
import com.karuna.ai.model.AIResponse;
import com.karuna.ai.model.ProviderHealth;

@Component
public class OpenAICompatibleProvider implements AIProvider {

	private final String apiKey;
	private final String model;
	private final String baseUrl;
	private final boolean enabled;

	public OpenAICompatibleProvider(
			@Value("${karuna.ai.openai.key:}") String apiKey,
			@Value("${karuna.ai.openai.model:gpt-4o-mini}") String model,
			@Value("${karuna.ai.openai.base-url:https://api.openai.com/v1}") String baseUrl,
			@Value("${karuna.ai.openai.enabled:false}") boolean enabled) {
		this.apiKey = apiKey;
		this.model = model;
		this.baseUrl = baseUrl;
		this.enabled = enabled;
	}

	@Override
	public String providerName() {
		return "openai-compatible";
	}

	@Override
	public AIResponse<String> chat(AIRequest request) {
		if (!enabled) {
			throw new ProviderUnavailableException(providerName() + " (disabled)");
		}
		throw new ProviderUnavailableException(providerName() + " not yet implemented");
	}

	@Override
	public <T> AIResponse<T> structuredChat(AIRequest request, Class<T> responseType) {
		if (!enabled) {
			throw new ProviderUnavailableException(providerName() + " (disabled)");
		}
		throw new ProviderUnavailableException(providerName() + " not yet implemented");
	}

	@Override
	public ProviderHealth health() {
		if (!enabled || apiKey == null || apiKey.isBlank()) {
			return new ProviderHealth(false, "Disabled or API key not configured", 0);
		}
		return new ProviderHealth(true, "Available (stub)", 0);
	}
}
