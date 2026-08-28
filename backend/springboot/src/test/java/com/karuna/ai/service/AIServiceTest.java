package com.karuna.ai.service;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import java.util.List;

import org.junit.jupiter.api.Test;

import com.karuna.ai.exception.InvalidAIResponseException;
import com.karuna.ai.exception.PromptValidationException;
import com.karuna.ai.model.AIProvider;
import com.karuna.ai.model.AIResponse;
import com.karuna.ai.model.ProviderHealth;
import com.karuna.ai.prompt.PromptTemplate;
import com.karuna.ai.schema.SchemaValidator;

class AIServiceTest {

	@Test
	void rejectsBlankPrompt() {
		SchemaValidator validator = new SchemaValidator();
		AIService service = new AIService(List.of(), validator);

		assertThrows(PromptValidationException.class, () -> service.chat(""));
		assertThrows(PromptValidationException.class, () -> service.chat(null));
	}

	@Test
	void returnsErrorWhenNoProviderAvailable() {
		SchemaValidator validator = new SchemaValidator();
		AIService service = new AIService(List.of(), validator);

		assertThrows(InvalidAIResponseException.class, () -> service.chat("hello"));
	}

	@Test
	void delegatesToDefaultProvider() {
		AIProvider provider = mock(AIProvider.class);
		when(provider.health()).thenReturn(new ProviderHealth(true, "ok", 10));
		when(provider.chat(org.mockito.ArgumentMatchers.any()))
				.thenReturn(AIResponse.of("response", com.karuna.ai.model.UsageMetadata.zero(),
						new com.karuna.ai.model.ProviderMetadata("gemini", "model", "stop", 10)));

		SchemaValidator validator = new SchemaValidator();
		AIService service = new AIService(List.of(provider), validator);

		AIResponse<String> response = service.chat("hello");
		assertEquals("response", response.content());
	}
}
