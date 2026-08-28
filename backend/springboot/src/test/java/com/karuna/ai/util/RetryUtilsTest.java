package com.karuna.ai.util;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.time.Duration;
import java.util.Set;

import org.junit.jupiter.api.Test;

import com.karuna.ai.exception.AIException;

class RetryUtilsTest {

	private final RetryUtils retryUtils = new RetryUtils();

	@Test
	void succeedsOnFirstAttempt() {
		int result = retryUtils.executeWithRetry(() -> 42, 3, Duration.ofMillis(10), Set.of());
		assertEquals(42, result);
	}

	@Test
	void retriesOnTransientFailure() {
		java.util.concurrent.atomic.AtomicInteger attempts = new java.util.concurrent.atomic.AtomicInteger(0);
		int result = retryUtils.executeWithRetry(() -> {
			if (attempts.incrementAndGet() < 3) {
				throw new RuntimeException("transient");
			}
			return 99;
		}, 5, Duration.ofMillis(10), Set.of());
		assertEquals(99, result);
		assertEquals(3, attempts.get());
	}

	@Test
	void throwsAfterMaxRetries() {
		java.util.concurrent.atomic.AtomicInteger attempts = new java.util.concurrent.atomic.AtomicInteger(0);
		assertThrows(AIException.class, () -> retryUtils.executeWithRetry(() -> {
			attempts.incrementAndGet();
			throw new RuntimeException("always fails");
		}, 2, Duration.ofMillis(10), Set.of()));
		assertEquals(2, attempts.get());
	}

	@Test
	void doesNotRetryNonRetryable() {
		java.util.concurrent.atomic.AtomicInteger attempts = new java.util.concurrent.atomic.AtomicInteger(0);
		assertThrows(RuntimeException.class, () -> retryUtils.executeWithRetry(() -> {
			attempts.incrementAndGet();
			throw new IllegalArgumentException("bad request");
		}, 3, Duration.ofMillis(10), Set.of(ex -> ex instanceof IllegalArgumentException)));
		assertEquals(1, attempts.get());
	}
}
