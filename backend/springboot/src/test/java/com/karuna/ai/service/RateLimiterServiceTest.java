package com.karuna.ai.service;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

class RateLimiterServiceTest {

	private final RateLimiterService service = new RateLimiterService();

	@Test
	void allowsRequestsUnderLimit() {
		for (int i = 0; i < 5; i++) {
			assertTrue(service.tryAcquire("test", 10));
		}
	}

	@Test
	void blocksRequestsOverLimit() {
		for (int i = 0; i < 10; i++) {
			service.tryAcquire("test", 10);
		}
		assertFalse(service.tryAcquire("test", 10));
	}

	@Test
	void isolatesKeys() {
		for (int i = 0; i < 10; i++) {
			service.tryAcquire("key1", 10);
		}
		assertFalse(service.tryAcquire("key1", 10));
		assertTrue(service.tryAcquire("key2", 10));
	}
}
