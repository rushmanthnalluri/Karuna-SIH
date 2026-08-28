package com.karuna.ai.prompt;

import java.util.Map;

public record PromptTemplate(String systemPrompt, String userPrompt, PromptVariables variables) {

	public PromptContext buildContext(String templateName) {
		return new PromptContext(templateName, systemPrompt, userPrompt, variables);
	}

	public String renderUserPrompt() {
		return new PromptContext("inline", systemPrompt, userPrompt, variables).renderedUserPrompt();
	}
}
