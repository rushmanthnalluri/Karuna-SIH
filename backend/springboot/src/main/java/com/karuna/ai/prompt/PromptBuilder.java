package com.karuna.ai.prompt;

import java.util.HashMap;
import java.util.Map;

public class PromptBuilder {

	private String systemPrompt;
	private final StringBuilder userPrompt = new StringBuilder();
	private final Map<String, String> variables = new HashMap<>();

	public PromptBuilder system(String systemPrompt) {
		this.systemPrompt = systemPrompt;
		return this;
	}

	public PromptBuilder user(String template, Map<String, String> variables) {
		this.userPrompt.append(template);
		this.variables.putAll(variables);
		return this;
	}

	public PromptBuilder user(String template) {
		this.userPrompt.append(template);
		return this;
	}

	public PromptTemplate build() {
		return new PromptTemplate(systemPrompt, userPrompt.toString(), PromptVariables.of(variables));
	}
}
