"""Frozen training memory and isolated verified-feedback subject overlays."""

import numpy as np


class CounterfactualKNNMemory:
    def __init__(self, embeddings, labels, summaries, activity_types, hard_adl, subject_ids=None):
        self.embeddings = np.asarray(embeddings, dtype=float)
        self.labels = np.asarray(labels, dtype=int)
        self.summaries = list(summaries)
        self.activity_types = np.asarray(activity_types).astype(str)
        self.hard_adl = np.asarray(hard_adl, dtype=bool)
        self.subject_ids = np.asarray(subject_ids).astype(str) if subject_ids is not None else np.full(len(self.labels), '')
        if self.embeddings.ndim != 2 or any(len(value) != len(self.labels) for value in (self.embeddings, self.summaries, self.activity_types, self.hard_adl, self.subject_ids)):
            raise ValueError('Memory arrays must have matching lengths.')
        if not np.isfinite(self.embeddings).all() or np.any(np.linalg.norm(self.embeddings, axis=1) < 1e-12):
            raise ValueError('Memory embeddings must be finite and nonzero.')
        if not np.isin(self.labels, [0, 1]).all():
            raise ValueError('Memory labels must be binary.')
        if not np.any(self.labels == 1) or not np.any((self.labels == 0) & self.hard_adl):
            raise ValueError('Memory requires training falls and verified hard ADLs.')
        self.embeddings = self.embeddings / np.linalg.norm(self.embeddings, axis=1, keepdims=True)

    def retrieve_counterfactual_anchors(self, query_z, k=4):
        if k < 2 or k % 2:
            raise ValueError('k must be an even number of at least two.')
        query = np.asarray(query_z, dtype=float).reshape(-1)
        if len(query) != self.embeddings.shape[1] or not np.isfinite(query).all() or np.linalg.norm(query) < 1e-12:
            raise ValueError('Query embedding must be finite, nonzero and match memory dimensions.')
        similarities = self.embeddings @ (query / np.linalg.norm(query))

        def anchors(mask):
            eligible = np.flatnonzero(mask)
            chosen = eligible[np.argsort(-similarities[eligible], kind='stable')[:k // 2]]
            return [{'similarity': float(similarities[index]), 'label': int(self.labels[index]),
                     'activity': self.activity_types[index], 'subject_id': self.subject_ids[index],
                     'summary': self.summaries[index]} for index in chosen]
        positive = anchors(self.labels == 1)
        negative = anchors((self.labels == 0) & self.hard_adl)
        if len(positive) < k // 2 or len(negative) < k // 2:
            raise ValueError('Insufficient fall or hard-ADL anchors for requested k.')
        chosen = positive + negative
        weights = np.array([1.0 / max(1e-4, 1.0 - item['similarity']) for item in chosen])
        probability = float(np.dot(weights, [item['label'] for item in chosen]) / weights.sum())
        return {'positive_anchors': positive, 'negative_anchors': negative, 'p_knn': probability}

    def fork_for_subject(self, subject_id):
        if str(subject_id) in set(self.subject_ids):
            raise ValueError('The test subject is already present in the frozen training memory.')
        return SubjectMemory(self, str(subject_id))


class SubjectMemory:
    """Deployment-only subject overlay; never use held-out feedback in LOSO evaluation."""

    def __init__(self, base, subject_id):
        self.subject_id = subject_id
        self.memory = CounterfactualKNNMemory(base.embeddings.copy(), base.labels.copy(), base.summaries,
                                              base.activity_types.copy(), base.hard_adl.copy(), base.subject_ids.copy())
        self.updated_indices = set()

    def retrieve_counterfactual_anchors(self, query_z, k=4):
        return self.memory.retrieve_counterfactual_anchors(query_z, k)

    def append_verified(self, embedding, label, summary, activity_type, hard_adl, sample_index):
        if sample_index in self.updated_indices:
            raise ValueError('A test window may only be added once.')
        vector = np.asarray(embedding, dtype=float).reshape(-1)
        if (len(vector) != self.memory.embeddings.shape[1] or not np.isfinite(vector).all()
                or np.linalg.norm(vector) < 1e-12 or label not in (0, 1)):
            raise ValueError('Verified feedback must include a finite embedding and binary label.')
        self.memory.embeddings = np.vstack((self.memory.embeddings, vector / np.linalg.norm(vector)))
        self.memory.labels = np.append(self.memory.labels, int(label))
        self.memory.summaries.append(summary)
        self.memory.activity_types = np.append(self.memory.activity_types, str(activity_type))
        self.memory.hard_adl = np.append(self.memory.hard_adl, bool(hard_adl))
        self.memory.subject_ids = np.append(self.memory.subject_ids, self.subject_id)
        self.updated_indices.add(sample_index)