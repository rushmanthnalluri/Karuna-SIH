package com.karuna.ai.schema;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import org.springframework.stereotype.Component;

import com.karuna.ai.exception.InvalidAIResponseException;
import com.karuna.ai.model.AIRequest;

@Component
public class SchemaValidator {

	public void validate(String json, AIRequest.JsonSchema schema) {
		List<String> errors = new ArrayList<>();
		if (schema == null || schema.schema() == null || schema.schema().isEmpty()) {
			return;
		}
		if (!"object".equalsIgnoreCase(schema.type())) {
			errors.add("Unsupported schema type: " + schema.type());
		}
		Map<String, Object> schemaMap = schema.schema();
		if (schemaMap.containsKey("required")) {
			@SuppressWarnings("unchecked")
			List<String> required = (List<String>) schemaMap.get("required");
			if (required != null) {
				for (String field : required) {
					if (!json.contains("\"" + field + "\"")) {
						errors.add("Missing required field: " + field);
					}
				}
			}
		}
		if (!errors.isEmpty()) {
			throw new InvalidAIResponseException("Schema validation failed: " + String.join(", ", errors));
		}
	}
}
