"""Count obstacle contact episodes; normal ground and intra-robot contacts excluded."""
class ContactMetrics:
    def __init__(self):
        self.events=[];self.samples={};self.last_stamp={};self.first_stamp={};self.max_gap={};self.ground=0
    def update(self, topic, stamp, pairs):
        self.first_stamp.setdefault(topic,stamp)
        self.samples[topic]=self.samples.get(topic,0)+1
        if topic in self.last_stamp:self.max_gap[topic]=max(self.max_gap.get(topic,0),stamp-self.last_stamp[topic])
        self.last_stamp[topic]=stamp
        hits=[]
        for a,b in pairs:
            if not a or not b:raise ValueError('Contact collision identity missing')
            if 'ground::' in a or 'ground::' in b:
                self.ground+=1;continue
            if 'car4wd::' in a and 'car4wd::' in b:continue
            hits.append((a,b))
        if hits:self.events.append(dict(topic=topic,stamp=stamp,pairs=hits))
    def summary(self, start, end, topics):
        events=sorted((e for e in self.events if start<=e['stamp']<=end),key=lambda e:e['stamp'])
        # Merge body/wheel reports within 50 ms into a single robot contact episode.
        episodes=sum(i==0 or e['stamp']-events[i-1]['stamp']>.05 for i,e in enumerate(events))
        covered=all(self.samples.get(t,0)>0 and self.first_stamp[t]-start<.1 and self.max_gap.get(t,0)<.1 and
                    end-self.last_stamp.get(t,start)<.1 for t in topics)
        return dict(contact_messages=self.samples,contact_coverage_verified=covered,
            contact_episodes=episodes,contact_hit_samples=len(events),ground_pairs_excluded=self.ground,
            contact_max_gap_s=self.max_gap,contact_last_stamp_s=self.last_stamp)
