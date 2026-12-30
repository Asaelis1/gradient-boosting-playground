export const SEX = ["male", "female"] as const;
export const EDUCATION = ["graduate school", "university", "high school", "other"] as const;
export const MARRIAGE = ["married", "single", "other"] as const;

export interface CreditApplication {
  credit_limit: number;
  sex: (typeof SEX)[number];
  education: (typeof EDUCATION)[number];
  marriage: (typeof MARRIAGE)[number];
  age: number;
  months_late: number[];
  bill_amounts: number[];
  paid_amounts: number[];
}

export const PAYS_ON_TIME: CreditApplication = {
  credit_limit: 200000,
  sex: "female",
  education: "university",
  marriage: "single",
  age: 34,
  months_late: [-1, -1, -1, -1, -1, -1],
  bill_amounts: [12000, 9500, 11000, 8000, 10500, 9000],
  paid_amounts: [12000, 9500, 11000, 8000, 10500, 9000],
};

export const BEHIND: CreditApplication = {
  credit_limit: 200000,
  sex: "female",
  education: "university",
  marriage: "single",
  age: 34,
  months_late: [2, 2, 1, 0, 0, 0],
  bill_amounts: [180000, 175000, 168000, 150000, 140000, 120000],
  paid_amounts: [2000, 2000, 5000, 6000, 8000, 10000],
};

export function validateApplication(raw: unknown): { ok: true; value: CreditApplication } | { ok: false; errors: string[] } {
  const errors: string[] = [];
  if (!raw || typeof raw !== "object") return { ok: false, errors: ["Application must be an object"] };
  const body = raw as Record<string, unknown>;
  const credit = Number(body.credit_limit);
  if (!Number.isFinite(credit) || credit <= 0) errors.push("credit_limit must be a number greater than 0");
  if (!SEX.includes(body.sex as (typeof SEX)[number])) errors.push("sex must be male or female");
  if (!EDUCATION.includes(body.education as (typeof EDUCATION)[number])) errors.push("education must be graduate school, university, high school or other");
  if (!MARRIAGE.includes(body.marriage as (typeof MARRIAGE)[number])) errors.push("marriage must be married, single or other");
  const age = Number(body.age);
  if (!Number.isInteger(age) || age < 18 || age > 100) errors.push("age must be an integer from 18 to 100");
  const months = body.months_late;
  if (!Array.isArray(months) || months.length !== 6) errors.push("months_late must contain exactly 6 integers");
  else if (months.some((v) => !Number.isInteger(v) || v < -2 || v > 8)) errors.push("each months_late value must be an integer from -2 to 8");
  for (const key of ["bill_amounts", "paid_amounts"] as const) {
    const list = body[key];
    if (!Array.isArray(list) || list.length !== 6) errors.push(`${key} must contain exactly 6 numbers`);
    else if (list.some((v) => typeof v !== "number" || !Number.isFinite(v))) errors.push(`${key} must contain finite numbers`);
  }
  if (errors.length) return { ok: false, errors };
  return {
    ok: true,
    value: {
      credit_limit: credit,
      sex: body.sex as CreditApplication["sex"],
      education: body.education as CreditApplication["education"],
      marriage: body.marriage as CreditApplication["marriage"],
      age,
      months_late: months as number[],
      bill_amounts: body.bill_amounts as number[],
      paid_amounts: body.paid_amounts as number[],
    },
  };
}

export function encodeApplication(app: CreditApplication): number[] {
  const sex = app.sex === "male" ? 1 : 2;
  const education = { "graduate school": 1, university: 2, "high school": 3, other: 4 }[app.education];
  const marriage = { married: 1, single: 2, other: 3 }[app.marriage];
  return [app.credit_limit, sex, education, marriage, app.age, ...app.months_late, ...app.bill_amounts, ...app.paid_amounts];
}

export function sameApplication(a: CreditApplication, b: CreditApplication): boolean {
  return JSON.stringify(encodeApplication(a)) === JSON.stringify(encodeApplication(b));
}
