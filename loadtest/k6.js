// k6 run -e GATEWAY_KEY=gw-... -e URL=http://localhost:8080 loadtest/k6.js
// Give the key a high requests-per-minute limit first, or this will measure the rate limiter.
import http from "k6/http";
import { check } from "k6";

export const options = {
  scenarios: {
    ramp: {
      executor: "ramping-arrival-rate", startRate: 10, timeUnit: "1s", preAllocatedVUs: 50, maxVUs: 500,
      stages: [{ target: 100, duration: "20s" }, { target: 100, duration: "30s" }, { target: 0, duration: "5s" }],
    },
  },
  thresholds: { http_req_failed: ["rate<0.01"] },
};

export default function () {
  // Half the traffic repeats 20 questions, which the exact cache should absorb.
  const ticket = Math.random() < 0.5 ? Math.floor(Math.random() * 20) : Math.floor(Math.random() * 1e9);
  const r = http.post(`${__ENV.URL || "http://localhost:8080"}/v1/chat/completions`,
    JSON.stringify({ model: "auto", messages: [{ role: "user", content: `What is the status of ticket ${ticket}?` }] }),
    { headers: { "Content-Type": "application/json", Authorization: `Bearer ${__ENV.GATEWAY_KEY}` } });
  check(r, { "status is 200": (res) => res.status === 200 });
}
