import { retry } from "./retry.js";

const BASE = "https://api.example.com";

export async function fetchUser(id) {
  const res = await retry(() => fetch(`${BASE}/users/${id}`), 3);
  return res.json();
}

export const formatName = (user) => `${user.first} ${user.last}`;

class Cache {
  constructor() {
    this.items = new Map();
  }

  get(key) {
    return this.items.get(key);
  }
}
