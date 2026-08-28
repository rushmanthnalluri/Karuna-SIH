package com.karuna.ai.prompt;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.Map;

import org.junit.jupiter.api.Test;

import com.karuna.ai.exception.PromptValidationException;

class PromptBuilderTest {

	@Test
	void buildsTemplateWithSystemAndUser() {
		PromptTemplate template = new PromptBuilder()
				.system("You are a helpful assistant.")
				.user("Hello {name}", Map.of("name", "World"))
				.build();

		assertEquals("You are a helpful assistant.", template.systemPrompt());
		assertEquals("Hello World", template.renderUserPrompt());
	}

	@Test
	void rendersContext() {
		PromptTemplate template = new PromptBuilder()
				.system("system")
				.user("question: {q}", Map.of("q", "What is AI?"))
				.build();

		PromptContext context = template.buildContext("test");
		assertEquals("test", context.templateName());
		assertEquals("system", context.systemPrompt());
		assertEquals("question: What is AI?", context.renderedUserPrompt());
	}
}
