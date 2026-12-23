import type { RawPassenger } from './types.ts';

/**
 * Parses an RFC 4180 CSV string supporting quoted fields with embedded commas
 * and escaped double-quotes (required for Titanic passenger names).
 */
export function parseCsvRows(csvText: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = '';
  let inQuotes = false;

  const text = csvText.replace(/^\uFEFF/, '');
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      row.push(field);
      field = '';
    } else if (ch === '\r') {
      if (text[i + 1] === '\n') i++;
      row.push(field);
      field = '';
      if (row.some((c) => c.length > 0)) rows.push(row);
      row = [];
    } else if (ch === '\n') {
      row.push(field);
      field = '';
      if (row.some((c) => c.length > 0)) rows.push(row);
      row = [];
    } else {
      field += ch;
    }
  }
  if (field.length > 0 || row.length > 0) {
    row.push(field);
    if (row.some((c) => c.length > 0)) rows.push(row);
  }
  return rows;
}

function toNumOrNull(val: string | undefined): number | null {
  if (val === undefined) return null;
  const trimmed = val.trim();
  if (trimmed === '') return null;
  const n = Number(trimmed);
  return Number.isFinite(n) ? n : null;
}

export function parseTitanicCsv(csvText: string, requireSurvived: boolean): RawPassenger[] {
  const rows = parseCsvRows(csvText);
  if (rows.length < 2) {
    throw new Error('CSV must include a header row and at least one passenger record.');
  }
  const header = rows[0].map((h) => h.trim());
  const idx = (name: string) => header.indexOf(name);

  const iPid = idx('PassengerId');
  const iSurv = idx('Survived');
  const iPclass = idx('Pclass');
  const iName = idx('Name');
  const iSex = idx('Sex');
  const iAge = idx('Age');
  const iSibSp = idx('SibSp');
  const iParch = idx('Parch');
  const iTicket = idx('Ticket');
  const iFare = idx('Fare');
  const iCabin = idx('Cabin');
  const iEmbarked = idx('Embarked');

  const requiredCols = ['PassengerId', 'Pclass', 'Name', 'Sex', 'SibSp', 'Parch', 'Ticket'];
  for (const col of requiredCols) {
    if (idx(col) === -1) {
      throw new Error(`Missing required column "${col}" in CSV header.`);
    }
  }
  if (requireSurvived && iSurv === -1) {
    throw new Error('Training CSV must contain a "Survived" column.');
  }

  const out: RawPassenger[] = [];
  for (let r = 1; r < rows.length; r++) {
    const cells = rows[r];
    if (cells.length < 4) continue;
    const rawSex = (cells[iSex] ?? '').trim().toLowerCase();
    const sex: 'male' | 'female' = rawSex === 'female' ? 'female' : 'male';
    const survVal = iSurv !== -1 ? toNumOrNull(cells[iSurv]) : null;
    if (requireSurvived && survVal === null) continue;

    out.push({
      PassengerId: Number(cells[iPid] ?? r),
      Survived: survVal === null ? null : survVal >= 0.5 ? 1 : 0,
      Pclass: toNumOrNull(cells[iPclass]) ?? 3,
      Name: (cells[iName] ?? '').trim(),
      Sex: sex,
      Age: iAge !== -1 ? toNumOrNull(cells[iAge]) : null,
      SibSp: toNumOrNull(cells[iSibSp]) ?? 0,
      Parch: toNumOrNull(cells[iParch]) ?? 0,
      Ticket: (cells[iTicket] ?? '').trim(),
      Fare: iFare !== -1 ? toNumOrNull(cells[iFare]) : null,
      Cabin: iCabin !== -1 ? (cells[iCabin] ?? '').trim() : '',
      Embarked: iEmbarked !== -1 ? (cells[iEmbarked] ?? '').trim() : '',
    });
  }
  return out;
}

export function buildSubmissionCsv(
  passengerIds: number[],
  probabilities: number[],
  threshold: number,
): string {
  const lines = ['PassengerId,Survived'];
  for (let i = 0; i < passengerIds.length; i++) {
    lines.push(`${passengerIds[i]},${probabilities[i] >= threshold ? 1 : 0}`);
  }
  return lines.join('\n') + '\n';
}

export function downloadTextFile(filename: string, content: string, mime = 'text/csv;charset=utf-8'): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
