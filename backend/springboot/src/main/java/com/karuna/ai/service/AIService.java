package com.karuna.ai.service;

import java.util.List;
import java.util.Map;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;

import com.karuna.ai.exception.InvalidAIResponseException;
import com.karuna.ai.exception.PromptValidationException;
import com.karuna.ai.model.AIProvider;
import com.karuna.ai.model.AIRequest;
import com.karuna.ai.model.AIResponse;
import com.karuna.ai.prompt.PromptContext;
import com.karuna.ai.prompt.PromptTemplate;
import com.karuna.ai.schema.SchemaValidator;

@Service
public class AIService {

	private static final Logger log = LoggerFactory.getLogger(AIService.class);

	private final List<AIProvider> providers;
	private final AIProvider defaultProvider;
	private final SchemaValidator schemaValidator;

	public AIService(List<AIProvider> providers, SchemaValidator schemaValidator) {
		this.providers = providers;
		this.schemaValidator = schemaValidator;
		this.defaultProvider = providers.stream()
				.filter(p -> p.health().available())
				.findFirst()
				.orElse(null);
	}

	public AIResponse<String> chat(String prompt) {
		validatePrompt(prompt);
		AIProvider provider = resolveProvider();
		AIRequest request = new AIRequest(prompt, List.of(), Map.of(), null);
		return provider.chat(request);
	}

	public <T> AIResponse<T> structuredChat(PromptTemplate template, Class<T> responseType) {
		validatePrompt(template.renderUserPrompt());
		AIProvider provider = resolveProvider();
		PromptContext context = template.buildContext("structured");
		AIRequest request = new AIRequest(
				context.systemPrompt(),
				List.of(new AIRequest.Message("user", context.renderedUserPrompt())),
				Map.of(),
				null);
		return provider.structuredChat(request, responseType);
	}

	public AIProvider getDefaultProvider() {
		return defaultProvider;
	}

	private AIProvider resolveProvider() {
		if (defaultProvider == null) {
			throw new InvalidAIResponseException("No AI provider available");
		}
		return defaultProvider;
	}

	private void validatePrompt(String prompt) {
		if (prompt == null || prompt.isBlank()) {
			throw new PromptValidationException("Prompt must not be blank");
		}
		if (prompt.length() > 100_000) {
			throw new PromptValidationException("Prompt exceeds maximum length of 100,000 characters");
		}
	}
}
