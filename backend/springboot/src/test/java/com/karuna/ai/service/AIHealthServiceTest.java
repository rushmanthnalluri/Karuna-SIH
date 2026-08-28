package com.karuna.ai.service;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import java.util.List;

import org.junit.jupiter.api.Test;

import com.karuna.ai.model.AIProvider;
import com.karuna.ai.model.ProviderHealth;

class AIHealthServiceTest {

	@Test
	void reportsProviderHealth() {
		AIProvider provider1 = mock(AIProvider.class);
		AIProvider provider2 = mock(AIProvider.class);
		when(provider1.providerName()).thenReturn("gemini");
		when(provider1.health()).thenReturn(new ProviderHealth(true, "ok", 10));
		when(provider2.providerName()).thenReturn("claude");
		when(provider2.health()).thenReturn(new ProviderHealth(false, "no key", 0));

		AIHealthService service = new AIHealthService(List.of(provider1, provider2));
		var health = service.health();

		assertEquals(2, health.size());
		assertTrue((Boolean) ((java.util.Map<?, ?>) health.get("gemini")).get("available"));
		assertFalse((Boolean) ((java.util.Map<?, ?>) health.get("claude")).get("available"));
	}
}
