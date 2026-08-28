package com.karuna.ai.provider;

import java.math.BigDecimal;
import java.time.Duration;
import java.util.List;
import java.util.Map;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.karuna.ai.client.AIClient;
import com.karuna.ai.exception.InvalidAIResponseException;
import com.karuna.ai.exception.ProviderUnavailableException;
import com.karuna.ai.model.AIProvider;
import com.karuna.ai.model.AIRequest;
import com.karuna.ai.model.AIResponse;
import com.karuna.ai.model.ProviderHealth;
import com.karuna.ai.model.ProviderMetadata;
import com.karuna.ai.model.UsageMetadata;
import com.karuna.ai.schema.SchemaValidator;

@Component
public class GeminiProvider implements AIProvider {

	private static final Logger log = LoggerFactory.getLogger(GeminiProvider.class);

	private final AIClient aiClient;
	private final ObjectMapper objectMapper;
	private final SchemaValidator schemaValidator;
	private final String apiKey;
	private final String model;

	public GeminiProvider(AIClient aiClient, ObjectMapper objectMapper, SchemaValidator schemaValidator,
			@Value("${karuna.ai.gemini.key:}") String apiKey,
			@Value("${karuna.ai.gemini.model:gemini-1.5-flash}") String model) {
		this.aiClient = aiClient;
		this.objectMapper = objectMapper;
		this.schemaValidator = schemaValidator;
		this.apiKey = apiKey;
		this.model = model;
	}

	@Override
	public String providerName() {
		return "gemini";
	}

	@Override
	public AIResponse<String> chat(AIRequest request) {
		validateEnabled();
		long start = System.currentTimeMillis();
		try {
			String url = "https://generativelanguage.googleapis.com/v1beta/models/" + model + ":generateContent?key=" + apiKey;
			String response = aiClient.post(url, Map.of(), request);
			String content = extractText(response);
			return AIResponse.of(content, UsageMetadata.zero(), metadata(start));
		} catch (Exception ex) {
			throw new ProviderUnavailableException(providerName(), ex);
		}
	}

	@Override
	public <T> AIResponse<T> structuredChat(AIRequest request, Class<T> responseType) {
		validateEnabled();
		long start = System.currentTimeMillis();
		try {
			String url = "https://generativelanguage.googleapis.com/v1beta/models/" + model + ":generateContent?key=" + apiKey;
			String response = aiClient.post(url, Map.of(), request);
			String content = extractText(response);
			if (request.schema() != null && request.schema().schema() != null) {
				schemaValidator.validate(content, request.schema());
			}
			T parsed = objectMapper.readValue(content, responseType);
			return AIResponse.of(parsed, UsageMetadata.zero(), metadata(start));
		} catch (Exception ex) {
			throw new InvalidAIResponseException("Gemini structured response parsing failed", ex);
		}
	}

	@Override
	public ProviderHealth health() {
		if (apiKey == null || apiKey.isBlank()) {
			return new ProviderHealth(false, "API key not configured", 0);
		}
		long start = System.currentTimeMillis();
		try {
			String url = "https://generativelanguage.googleapis.com/v1beta/models?key=" + apiKey;
			aiClient.post(url, Map.of(), new AIRequest("health", List.of(), Map.of(), null));
			return new ProviderHealth(true, "Available", System.currentTimeMillis() - start);
		} catch (Exception ex) {
			return new ProviderHealth(false, ex.getMessage(), System.currentTimeMillis() - start);
		}
	}

	private void validateEnabled() {
		if (apiKey == null || apiKey.isBlank()) {
			throw new ProviderUnavailableException(providerName());
		}
	}

	private String extractText(String json) {
		try {
			Map<String, Object> map = objectMapper.readValue(json, Map.class);
			Object candidates = map.get("candidates");
			if (candidates instanceof List<?> list && !list.isEmpty()) {
				Object first = list.getFirst();
				if (first instanceof Map<?, ?> candidate) {
					Object content = candidate.get("content");
					if (content instanceof Map<?, ?> contentMap) {
						Object parts = contentMap.get("parts");
						if (parts instanceof List<?> partList && !partList.isEmpty()) {
							Object part = partList.getFirst();
							if (part instanceof Map<?, ?> partMap) {
								Object text = partMap.get("text");
								if (text instanceof String str) {
									return str;
								}
							}
						}
					}
				}
			}
			return json;
		} catch (Exception ex) {
			return json;
		}
	}

	private ProviderMetadata metadata(long start) {
		return new ProviderMetadata(providerName(), model, "stop", System.currentTimeMillis() - start);
	}
}
