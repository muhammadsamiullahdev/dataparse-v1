export const CURRENCIES = ["USD", "EUR", "RM", "RP", "INR", "PKR", "AED", "SAR"] as const;
export type SupportedCurrency = (typeof CURRENCIES)[number];

const SYMBOLS: Record<SupportedCurrency, string> = {
  USD: "$", EUR: "€", RM: "RM", RP: "Rp", INR: "₹", PKR: "Rs", AED: "د.إ", SAR: "ر.س",
};

export function currencySymbol(currency?: string | null): string {
  return SYMBOLS[normalizeCurrency(currency)];
}

export function normalizeCurrency(currency?: string | null): SupportedCurrency {
  if (currency === "MYR") return "RM";
  if (currency === "IDR") return "RP";
  return CURRENCIES.find((item) => item === currency) || "USD";
}

export function formatMoney(cents: number, currency?: string | null): string {
  return `${cents < 0 ? "-" : ""}${currencySymbol(currency)}${(Math.abs(cents) / 100).toFixed(2)}`;
}
