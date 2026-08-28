package com.karuna.ai.schema;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.Test;

import com.karuna.ai.exception.InvalidAIResponseException;
import com.karuna.ai.model.AIRequest;

class SchemaValidatorTest {

	private final SchemaValidator validator = new SchemaValidator();

	@Test
	void passesForNullSchema() {
		validator.validate("{\"foo\":\"bar\"}", null);
	}

	@Test
	void passesForEmptySchema() {
		validator.validate("{\"foo\":\"bar\"}", new AIRequest.JsonSchema("object", Map.of()));
	}

	@Test
	void failsForMissingRequiredField() {
		InvalidAIResponseException ex = assertThrows(InvalidAIResponseException.class, () -> validator.validate(
				"{\"name\":\"test\"}",
				new AIRequest.JsonSchema("object", Map.of("required", List.of("name", "age")))));
		assertEquals("Schema validation failed: Missing required field: age", ex.getMessage());
	}
}
