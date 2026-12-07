import {
  CheckCircle2,
  Circle,
  Loader2,
  PanelRightClose,
  XCircle,
} from 'lucide-react';
import { useState } from 'react';
import type {
  AgentsStatusResponse,
  RoleAssignmentInfo,
  RoleCapabilityPayload,
} from '../services/studioApi';
import type {
  AgentTimelineEvent,
  PlanStep,
  SimulatedModel,
  TelemetrySnapshot,
} from '../types/studio';

interface AgentCollabPanelProps {
  width: number;
  models: SimulatedModel[];
  roleAssignments?: Record<string, RoleAssignmentInfo>;
  agentStatus?: AgentsStatusResponse | null;
  executionStrategy?: string | null;
  activeRoleText?: string | null;
  verificationStatus?: string | null;
  planSteps: PlanStep[];
  timeline: AgentTimelineEvent[];
  telemetry: TelemetrySnapshot;
  onOpenFile: (path: string) => void;
  onCollapse: () => void;
}

type CollabSubTab = 'overview' | 'timeline' | 'tokens';

function roleBadgeText(
  role: RoleCapabilityPayload,
  isLiveSseRole: boolean
): string {
  if (isLiveSseRole || role.live_state === 'executing') return 'active';
  if (!role.implemented) return 'configured only';
  if (!role.config_enabled) return 'disabled';
  if (role.implementation_level === 'partial_cloud_only') {
    return role.effective_cloud_allowed ? 'cloud gate' : 'cloud prohibited';
  }
  if (role.readiness_status === 'IMPLEMENTED') return 'implemented';
  if (role.readiness_status === 'NOT_VERIFIED') return 'not verified';
  if (role.model_available === false) return 'missing model';
  return 'unavailable';
}

export function AgentCollabPanel({
  width,
  models,
  roleAssignments,
  agentStatus,
  executionStrategy,
  activeRoleText,
  verificationStatus,
  planSteps,
  timeline,
  telemetry,
  onOpenFile,
  onCollapse,
}: AgentCollabPanelProps) {
  const [subTab, setSubTab] = useState<CollabSubTab>('overview');

  const renderStepIcon = (status: PlanStep['status']) => {
    if (status === 'done') {
      return (
        <CheckCircle2
          size={13}
          style={{ color: 'var(--status-success)', flexShrink: 0 }}
        />
      );
    }
    if (status === 'active') {
      return (
        <Loader2 size={13} style={{ color: 'var(--accent)', flexShrink: 0 }} />
      );
    }
    if (status === 'error') {
      return (
        <XCircle
          size={13}
          style={{ color: 'var(--status-error)', flexShrink: 0 }}
        />
      );
    }
    return (
      <Circle size={13} style={{ color: 'var(--text-dim)', flexShrink: 0 }} />
    );
  };

  return (
    <aside className="agent-sidebar" style={{ width }}>
      <div className="panel-header">
        <span>Agent</span>
        <button
          type="button"
          className="icon-btn"
          onClick={onCollapse}
          title="Collapse agent panel"
        >
          <PanelRightClose size={13} />
        </button>
      </div>

      <div className="collab-tabs">
        <button
          type="button"
          className={`collab-tab-btn ${subTab === 'overview' ? 'active' : ''}`}
          onClick={() => setSubTab('overview')}
        >
          Overview
        </button>
        <button
          type="button"
          className={`collab-tab-btn ${subTab === 'timeline' ? 'active' : ''}`}
          onClick={() => setSubTab('timeline')}
        >
          Timeline
        </button>
        <button
          type="button"
          className={`collab-tab-btn ${subTab === 'tokens' ? 'active' : ''}`}
          onClick={() => setSubTab('tokens')}
        >
          Tokens
        </button>
      </div>

      <div className="panel-scroll">
        {subTab === 'overview' && (
          <div>
            {(executionStrategy || activeRoleText || verificationStatus) && (
              <div
                className="flat-row"
                style={{
                  marginBottom: 8,
                  padding: '6px 8px',
                  borderRadius: 5,
                  border: '1px solid var(--border-subtle)',
                  background: 'var(--bg-input)',
                  fontSize: 11,
                }}
              >
                {activeRoleText && (
                  <div style={{ display: 'flex', justifyContent: 'space-between', gap: 6 }}>
                    <span style={{ color: 'var(--text-dim)' }}>Active Role</span>
                    <span style={{ color: 'var(--accent)', fontWeight: 500 }}>{activeRoleText}</span>
                  </div>
                )}
                {executionStrategy && (
                  <div style={{ display: 'flex', justifyContent: 'space-between', gap: 6, marginTop: 2 }}>
                    <span style={{ color: 'var(--text-dim)' }}>Strategy</span>
                    <span>{executionStrategy}</span>
                  </div>
                )}
                {verificationStatus && (
                  <div style={{ display: 'flex', justifyContent: 'space-between', gap: 6, marginTop: 2 }}>
                    <span style={{ color: 'var(--text-dim)' }}>Verification</span>
                    <span style={{ fontWeight: 500 }}>{verificationStatus}</span>
                  </div>
                )}
              </div>
            )}

            <div className="section-label">
              <span>Role Capabilities</span>
              <span>
                {agentStatus
                  ? `${agentStatus.distinct_local_models_count} models · ${agentStatus.roles.length} roles`
                  : roleAssignments
                    ? Object.keys(roleAssignments).length
                    : models.length}
              </span>
            </div>

            {agentStatus && (
              <div
                style={{
                  fontSize: 10.5,
                  color: 'var(--text-dim)',
                  padding: '2px 2px 6px',
                  display: 'flex',
                  justifyContent: 'space-between',
                  gap: 6,
                }}
              >
                <span>
                  {agentStatus.local_only_enforced
                    ? 'Local-only · Cloud prohibited'
                    : 'Cloud review mode'}
                </span>
                <span>
                  {agentStatus.operational_local_roles_count}/
                  {agentStatus.implemented_roles_count} ready
                </span>
              </div>
            )}

            {agentStatus && agentStatus.roles.length > 0
              ? agentStatus.roles.map((r) => {
                  const sseMatch = Boolean(
                    activeRoleText &&
                      activeRoleText.toLowerCase().startsWith(r.role.toLowerCase())
                  );
                  const isActiveNow = sseMatch || r.live_state === 'executing';
                  const dotStatus = isActiveNow
                    ? 'active'
                    : r.readiness_status === 'IMPLEMENTED'
                      ? 'standby'
                      : 'idle';
                  const badge = roleBadgeText(r, sseMatch);
                  return (
                    <div
                      key={r.role}
                      className="compact-model-row"
                      title={`${r.role}: ${r.provider}/${r.model} — ${r.execution_mechanism} [${r.cloud_policy}]`}
                    >
                      <div style={{ display: 'flex', alignItems: 'center', gap: 7, minWidth: 0 }}>
                        <span className={`status-dot ${dotStatus}`} />
                        <span
                          style={{
                            fontSize: 11.5,
                            fontWeight: 500,
                            overflow: 'hidden',
                            textOverflow: 'ellipsis',
                            whiteSpace: 'nowrap',
                          }}
                        >
                          {r.model}
                        </span>
                      </div>
                      <span
                        style={{
                          fontSize: 10,
                          color: isActiveNow
                            ? 'var(--accent)'
                            : r.readiness_status === 'IMPLEMENTED'
                              ? 'var(--text-muted)'
                              : 'var(--text-dim)',
                          flexShrink: 0,
                        }}
                      >
                        {r.role} · {badge}
                      </span>
                    </div>
                  );
                })
              : roleAssignments && Object.keys(roleAssignments).length > 0
                ? Object.entries(roleAssignments).map(([roleName, info]) => {
                    const isCloud = info.is_cloud === 'true';
                    const isUnimplemented = info.implemented === 'false';
                    const matching = models.find((m) => m.id === info.model);
                    const dotStatus =
                      isCloud || isUnimplemented
                        ? 'idle'
                        : matching?.status ?? 'standby';
                    const suffix = isCloud
                      ? ' · cloud prohibited'
                      : isUnimplemented
                        ? ' · configured only'
                        : '';
                    return (
                      <div
                        key={roleName}
                        className="compact-model-row"
                        title={info.execution_mechanism ?? `${roleName}: ${info.model}`}
                      >
                        <div style={{ display: 'flex', alignItems: 'center', gap: 7, minWidth: 0 }}>
                          <span className={`status-dot ${dotStatus}`} />
                          <span
                            style={{
                              fontSize: 11.5,
                              fontWeight: 500,
                              overflow: 'hidden',
                              textOverflow: 'ellipsis',
                              whiteSpace: 'nowrap',
                            }}
                          >
                            {info.model}
                          </span>
                        </div>
                        <span style={{ fontSize: 10.5, color: 'var(--text-dim)', flexShrink: 0 }}>
                          {roleName}
                          {suffix}
                        </span>
                      </div>
                    );
                  })
                : models.map((model) => (
                    <div key={model.id} className="compact-model-row">
                      <div style={{ display: 'flex', alignItems: 'center', gap: 7, minWidth: 0 }}>
                        <span className={`status-dot ${model.status}`} />
                        <span
                          style={{
                            fontSize: 11.5,
                            fontWeight: 500,
                            overflow: 'hidden',
                            textOverflow: 'ellipsis',
                            whiteSpace: 'nowrap',
                          }}
                        >
                          {model.name}
                        </span>
                      </div>
                      <span style={{ fontSize: 10.5, color: 'var(--text-dim)', flexShrink: 0 }}>
                        {model.role}
                      </span>
                    </div>
                  ))}

            <div className="section-label" style={{ marginTop: 10 }}>
              <span>Execution Checklist</span>
              <span>
                {planSteps.filter((s) => s.status === 'done').length}/
                {planSteps.length}
              </span>
            </div>

            {planSteps.map((step) => (
              <div key={step.id} className="flat-row">
                <div style={{ display: 'flex', alignItems: 'flex-start', gap: 7 }}>
                  <div style={{ marginTop: 2 }}>{renderStepIcon(step.status)}</div>
                  <div style={{ flex: 1, minWidth: 0 }}>
                    <div style={{ fontSize: 11.5, fontWeight: 500 }}>
                      {step.title}
                    </div>
                    <div
                      style={{
                        fontSize: 11,
                        color: 'var(--text-muted)',
                        marginTop: 1,
                      }}
                    >
                      {step.detail}
                    </div>
                    {step.fileRef && (
                      <button
                        type="button"
                        onClick={() => onOpenFile(step.fileRef!)}
                        style={{
                          border: 'none',
                          background: 'transparent',
                          padding: 0,
                          marginTop: 3,
                          color: 'var(--accent)',
                          cursor: 'pointer',
                          fontSize: 10.5,
                        }}
                      >
                        {step.fileRef}
                      </button>
                    )}
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}

        {subTab === 'timeline' && (
          <div>
            {timeline.map((evt) => (
              <div key={evt.id} className="flat-row">
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 6,
                  }}
                >
                  <span style={{ fontSize: 11.5, fontWeight: 500 }}>
                    {evt.title}
                  </span>
                  <span style={{ fontSize: 10, color: 'var(--text-dim)' }}>
                    {evt.timestamp}
                  </span>
                </div>
                <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 2 }}>
                  {evt.detail}
                </div>
                <div style={{ fontSize: 10, color: 'var(--text-dim)', marginTop: 3 }}>
                  {evt.agentName} · {evt.kind}
                </div>
              </div>
            ))}
          </div>
        )}

        {subTab === 'tokens' && (
          <div>
            <div className="flat-row" style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-muted)', fontSize: 11.5 }}>
                Prompt Tokens
              </span>
              <strong>{telemetry.totalPromptTokens.toLocaleString()}</strong>
            </div>
            <div className="flat-row" style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-muted)', fontSize: 11.5 }}>
                Completion Tokens
              </span>
              <strong>{telemetry.totalCompletionTokens.toLocaleString()}</strong>
            </div>
            <div className="flat-row" style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-muted)', fontSize: 11.5 }}>
                Model Calls
              </span>
              <strong>{telemetry.totalCalls}</strong>
            </div>
            <div className="flat-row" style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-muted)', fontSize: 11.5 }}>
                Avg Latency
              </span>
              <strong>{telemetry.avgLatencyMs}ms</strong>
            </div>

            <div className="section-label" style={{ marginTop: 10 }}>
              <span>Call History</span>
            </div>
            {telemetry.callHistory.length === 0 ? (
              <div style={{ fontSize: 11, color: 'var(--text-dim)', padding: '6px 2px' }}>
                No calls recorded yet.
              </div>
            ) : (
              telemetry.callHistory.slice(0, 10).map((c) => (
                <div
                  key={c.id}
                  className="flat-row"
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    fontSize: 11,
                  }}
                >
                  <div>
                    <div>{c.modelName}</div>
                    <div style={{ fontSize: 10, color: 'var(--text-dim)' }}>
                      {c.timestamp} · {c.mode}
                    </div>
                  </div>
                  <div style={{ textAlign: 'right' }}>
                    <div style={{ color: 'var(--accent)' }}>
                      {c.promptTokens + c.completionTokens} tok
                    </div>
                    <div style={{ fontSize: 10, color: 'var(--text-dim)' }}>
                      {c.latencyMs}ms
                    </div>
                  </div>
                </div>
              ))
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
