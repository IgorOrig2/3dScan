import { describe, expect, it } from 'vitest';
import { IDBFactory } from 'fake-indexeddb';
import { ProjectStore, type SavedProject } from '@core/project-store';

function project(): SavedProject {
  return { version: 1, name: 'Лицо', activeId: 'f1', fragments: [{ id: 'f1', name: 'Скан', mesh: { positions: new Float32Array([0,0,0, 1,0,0, 0,1,0]), indices: new Uint32Array([0,1,2]) } }], draft: null };
}
describe('local project persistence', () => {
  it('persists typed geometry, snapshots queued changes, and replaces all data on clear', async () => {
    const factory = new IDBFactory(), store = new ProjectStore(factory);
    const first = project();
    const a = store.save(first);
    first.name = 'Изменено'; first.fragments[0].mesh.positions[3] = 9;
    await a;
    let loaded = await new ProjectStore(factory).load();
    expect(loaded?.name).toBe('Лицо'); expect(loaded?.fragments[0].mesh.positions[3]).toBe(1);
    const draft = project().fragments[0].mesh;
    await Promise.all([store.save({ ...first, draft }), store.save({ version: 1, name: 'Без названия', fragments: [], activeId: null, draft: null })]);
    loaded = await store.load();
    expect(loaded).toMatchObject({ fragments: [], draft: null, activeId: null });
  });
});

describe('storage errors', () => {
  it('reports an unavailable database instead of claiming the project was saved', async () => {
    const factory = new IDBFactory();
    const store = new ProjectStore(factory);
    const db = await new Promise<IDBDatabase>((resolve, reject) => {
      const req = factory.open('senseforge-project-v1', 1);
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
    await store.load();
    db.close();
    // A closed database connection cannot silently accept a write.
    const internal = store as unknown as { database: Promise<IDBDatabase> };
    (await internal.database).close();
    await expect(store.save(project())).rejects.toThrow();
    await expect(store.save(project())).rejects.toThrow();
  });
});
