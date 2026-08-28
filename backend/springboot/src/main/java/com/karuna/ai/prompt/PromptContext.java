package com.karuna.ai.prompt;

import java.util.Map;

public record PromptContext(
		String templateName,
		String systemPrompt,
		String userPrompt,
		PromptVariables variables) {

	public PromptContext(String templateName, String systemPrompt, String userPrompt, PromptVariables variables) {
		this.templateName = templateName;
		this.systemPrompt = systemPrompt;
		this.userPrompt = userPrompt;
		this.variables = variables;
	}

	public String renderedUserPrompt() {
		String result = userPrompt;
		if (variables != null && variables.values() != null) {
			for (Map.Entry<String, String> entry : variables.values().entrySet()) {
				result = result.replace("{" + entry.getKey() + "}", entry.getValue());
			}
		}
		return result;
	}
}
