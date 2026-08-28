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
public class ClaudeProvider implements AIProvider {

	private static final Logger log = LoggerFactory.getLogger(ClaudeProvider.class);

	private final AIClient aiClient;
	private final ObjectMapper objectMapper;
	private final SchemaValidator schemaValidator;
	private final String apiKey;
	private final String model;

	public ClaudeProvider(AIClient aiClient, ObjectMapper objectMapper, SchemaValidator schemaValidator,
			@Value("${karuna.ai.claude.key:}") String apiKey,
			@Value("${karuna.ai.claude.model:claude-3-5-haiku-20241022}") String model) {
		this.aiClient = aiClient;
		this.objectMapper = objectMapper;
		this.schemaValidator = schemaValidator;
		this.apiKey = apiKey;
		this.model = model;
	}

	@Override
	public String providerName() {
		return "claude";
	}

	@Override
	public AIResponse<String> chat(AIRequest request) {
		validateEnabled();
		long start = System.currentTimeMillis();
		try {
			String url = "https://api.anthropic.com/v1/messages";
			Map<String, Object> payload = buildPayload(request);
			String body = objectMapper.writeValueAsString(payload);
			String response = aiClient.post(url, Map.of("x-api-key", apiKey, "anthropic-version", "2023-06-01",
					"Content-Type", "application/json"), new AIRequest(body, List.of(), Map.of(), null));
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
			String url = "https://api.anthropic.com/v1/messages";
			Map<String, Object> payload = buildPayload(request);
			String body = objectMapper.writeValueAsString(payload);
			String response = aiClient.post(url, Map.of("x-api-key", apiKey, "anthropic-version", "2023-06-01",
					"Content-Type", "application/json"), new AIRequest(body, List.of(), Map.of(), null));
			String content = extractText(response);
			if (request.schema() != null && request.schema().schema() != null) {
				schemaValidator.validate(content, request.schema());
			}
			T parsed = objectMapper.readValue(content, responseType);
			return AIResponse.of(parsed, UsageMetadata.zero(), metadata(start));
		} catch (Exception ex) {
			throw new InvalidAIResponseException("Claude structured response parsing failed", ex);
		}
	}

	@Override
	public ProviderHealth health() {
		if (apiKey == null || apiKey.isBlank()) {
			return new ProviderHealth(false, "API key not configured", 0);
		}
		long start = System.currentTimeMillis();
		try {
			String url = "https://api.anthropic.com/v1/messages";
			Map<String, Object> payload = Map.of(
					"model", model,
					"max_tokens", 1,
					"messages", List.of(Map.of("role", "user", "content", "ping"))
			);
			String body = objectMapper.writeValueAsString(payload);
			aiClient.post(url, Map.of("x-api-key", apiKey, "anthropic-version", "2023-06-01",
					"Content-Type", "application/json"), new AIRequest(body, List.of(), Map.of(), null));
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

	private Map<String, Object> buildPayload(AIRequest request) {
		java.util.List<Map<String, String>> messages = new java.util.ArrayList<>();
		if (request.messages() != null) {
			for (AIRequest.Message m : request.messages()) {
				messages.add(Map.of("role", m.role(), "content", m.content()));
			}
		}
		if (messages.isEmpty() && request.prompt() != null) {
			messages.add(Map.of("role", "user", "content", request.prompt()));
		}
		return Map.of(
				"model", model,
				"max_tokens", request.parameters().getOrDefault("max_tokens", 1024),
				"messages", messages
		);
	}

	private String extractText(String json) {
		try {
			Map<String, Object> map = objectMapper.readValue(json, Map.class);
			Object contentObj = map.get("content");
			if (contentObj instanceof List<?> list && !list.isEmpty()) {
				Object first = list.getFirst();
				if (first instanceof Map<?, ?> part) {
					Object text = part.get("text");
					if (text instanceof String str) {
						return str;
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
