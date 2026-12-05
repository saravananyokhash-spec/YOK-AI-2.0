import {
  Activity,
  Cpu,
  Files,
  GitCompare,
  Search,
  Settings2,
} from 'lucide-react';
import type { ActivityRailView } from '../types/studio';

interface ActivityRailProps {
  activeView: ActivityRailView;
  collapsed: boolean;
  pendingDiffCount: number;
  onSelectView: (view: ActivityRailView) => void;
  onOpenCommandPalette: () => void;
}

const RAIL_ITEMS: Array<{
  id: ActivityRailView;
  label: string;
  icon: typeof Files;
}> = [
  { id: 'explorer', label: 'Workspace Explorer', icon: Files },
  { id: 'search', label: 'Search Virtual Files', icon: Search },
  { id: 'diffs', label: 'Mock Diff Review Queue', icon: GitCompare },
  { id: 'telemetry', label: 'Token & Model Dashboard', icon: Activity },
  { id: 'models', label: 'Simulated Models', icon: Cpu },
];

export function ActivityRail({
  activeView,
  collapsed,
  pendingDiffCount,
  onSelectView,
  onOpenCommandPalette,
}: ActivityRailProps) {
  return (
    <aside className="activity-rail" aria-label="Activity Rail">
      <div className="rail-group">
        {RAIL_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = !collapsed && activeView === item.id;
          return (
            <button
              key={item.id}
              type="button"
              className={`rail-btn ${isActive ? 'active' : ''}`}
              onClick={() => onSelectView(item.id)}
              title={item.label}
            >
              <Icon size={16} />
              {item.id === 'diffs' && pendingDiffCount > 0 && (
                <span className="rail-badge">{pendingDiffCount}</span>
              )}
            </button>
          );
        })}
      </div>

      <div className="rail-group">
        <button
          type="button"
          className="rail-btn"
          onClick={onOpenCommandPalette}
          title="Command Palette & Preferences (Ctrl+K)"
        >
          <Settings2 size={16} />
        </button>
      </div>
    </aside>
  );
}
