package com.karuna.ai.service;

import java.time.Duration;
import java.time.Instant;
import java.util.ArrayDeque;
import java.util.Deque;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

import org.springframework.stereotype.Service;

@Service
public class RateLimiterService {

	private final Map<String, Deque<Instant>> buckets = new ConcurrentHashMap<>();

	public synchronized boolean tryAcquire(String key, int requestsPerMinute) {
		Instant now = Instant.now();
		Instant windowStart = now.minus(Duration.ofMinutes(1));
		Deque<Instant> queue = buckets.computeIfAbsent(key, k -> new ArrayDeque<>());
		while (!queue.isEmpty() && queue.peekFirst().isBefore(windowStart)) {
			queue.pollFirst();
		}
		if (queue.size() >= requestsPerMinute) {
			return false;
		}
		queue.addLast(now);
		return true;
	}
}
