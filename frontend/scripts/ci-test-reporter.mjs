// A deliberately small receipt and JS API guard, imported before audited tests.
// Native addons are disabled for tests. This is not an operating-system sandbox.
import fs from 'node:fs';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { syncBuiltinESMExports } from 'node:module';
import net from 'node:net';
import tls from 'node:tls';
import http from 'node:http';
import https from 'node:https';
import dns from 'node:dns';
import childProcess from 'node:child_process';
import dgram from 'node:dgram';
import http2 from 'node:http2';

const state = { denied_network: 0, denied_subprocess: 0 };
const deniedNetwork = () => { state.denied_network++; throw Object.assign(new Error('CI network denied'), { code: 'DOCMIND_CI_NETWORK_DENIED' }); };
const deniedSubprocess = () => { state.denied_subprocess++; throw Object.assign(new Error('CI child process denied'), { code: 'DOCMIND_CI_CHILD_DENIED' }); };
for (const [object, names] of [
  [net, ['connect', 'createConnection']], [net.Socket.prototype, ['connect']],
  [net.Server.prototype, ['listen']], [tls, ['connect']],
  [http, ['request', 'get']], [https, ['request', 'get']],
  [http2, ['connect']], [dgram, ['createSocket']],
  [dgram.Socket.prototype, ['send', 'connect', 'bind']],
  [dns, ['lookup', 'resolve', 'resolve4', 'resolve6', 'resolveAny', 'resolveCname', 'resolveMx', 'resolveNs', 'resolveTxt', 'reverse']],
  [dns.promises, ['lookup', 'resolve', 'resolve4', 'resolve6', 'resolveAny', 'resolveCname', 'resolveMx', 'resolveNs', 'resolveTxt', 'reverse']],
]) for (const name of names) object[name] = deniedNetwork;
for (const Resolver of [dns.Resolver, dns.promises.Resolver]) {
  for (const name of Object.getOwnPropertyNames(Resolver.prototype)) {
    if (name.startsWith('resolve') || name === 'reverse') Resolver.prototype[name] = deniedNetwork;
  }
}
for (const name of ['exec', 'execFile', 'execSync', 'execFileSync', 'spawn', 'spawnSync', 'fork']) childProcess[name] = deniedSubprocess;
globalThis.fetch = async () => deniedNetwork();
if ('WebSocket' in globalThis) globalThis.WebSocket = class { constructor() { deniedNetwork(); } };
syncBuiltinESMExports();

export default async function* reporter(events) {
  const contract = JSON.parse(fs.readFileSync(process.env.DOCMIND_CI_NODE_CONTRACT, 'utf8'));
  const expected = new Set(contract.expected_nodes.map(n => `${n.file}:${n.name_sha256}`));
  const rows = [];
  let unplanned = 0;
  try {
    for await (const event of events) {
      if (!['test:pass', 'test:fail'].includes(event.type)) continue;
      const data = event.data;
      const file = data.file ? path.relative(contract.source_root, data.file).split(path.sep).join('/') : '';
      const name_sha256 = createHash('sha256').update(String(data.name)).digest('hex');
      if (!expected.has(`${file}:${name_sha256}`) || data.nesting !== 0 || rows.length >= contract.max_tests) { unplanned++; continue; }
      let failure_type = data.details?.error?.cause?.name ?? data.details?.error?.name ?? null;
      if (failure_type !== null && !/^[A-Za-z_][A-Za-z0-9_]{0,63}$/.test(failure_type)) failure_type = 'Error';
      rows.push({ file, name_sha256, status: event.type === 'test:pass' && !data.skip && !data.todo ? 'passed' : 'failed', skip: Boolean(data.skip), todo: Boolean(data.todo), failure_type });
    }
  } finally {
    const distinct = new Set(rows.map(n => `${n.file}:${n.name_sha256}`));
    const passed = rows.length === contract.max_tests && distinct.size === expected.size && rows.every(n => n.status === 'passed') && !state.denied_network && !state.denied_subprocess && !unplanned;
    const failureTypes = new Map();
    for (const row of rows) if (row.failure_type !== null) failureTypes.set(row.failure_type, (failureTypes.get(row.failure_type) ?? 0) + 1);
    fs.writeFileSync(contract.result_file, JSON.stringify({ schema_version: 'docmind-ci-node-results-v1', nodes: rows, collected: rows.length, passed: rows.filter(n => n.status === 'passed').length, failed: rows.filter(n => n.status !== 'passed').length, skipped: rows.filter(n => n.skip).length, todo: rows.filter(n => n.todo).length, failure_type_counts: Object.fromEntries(failureTypes), ...state, unplanned_events: unplanned, status: passed ? 'passed' : 'failed' }));
    if (!passed) process.exitCode = 1;
  }
  yield ''; // Never forward assertion text, stdout, diagnostics, names or values.
}
